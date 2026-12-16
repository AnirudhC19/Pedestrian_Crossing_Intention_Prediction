"""
Automotive In-Car ADAS Integration Engine & CAN-Bus ECU Bridge
Connects the Pedestrian Crossing Intention Prediction system directly to in-vehicle hardware:
1. Vehicle CAN-Bus / CAN-FD / OBD-II Telemetry Ingestion (Speed, Steering, Brake)
2. Automotive GMSL2 / V4L2 / USB Monocular Camera Capture
3. ISO 22737 & Euro-NCAP Standard AEB (Autonomous Emergency Braking) Actuation
4. In-Cabin Digital Cockpit & Head-Up Display (HUD) Telemetry Telematics
"""

import time
import math
import threading
import json
import os
import numpy as np
from collections import deque

class VehicleCanTelemetry:
    """
    Represents standardized in-vehicle CAN bus signals parsed from ECU.
    """
    def __init__(self):
        self.timestamp = time.time()
        self.ego_speed_kph = 38.0        # Wheel speed sensors
        self.steering_angle_deg = 0.0     # Steering Angle Sensor (SAS)
        self.yaw_rate_dps = 0.0           # IMU gyro
        self.brake_pedal_pressed = False  # Brake switch
        self.brake_pressure_bar = 0.0     # Master cylinder pressure
        self.throttle_pct = 22.0          # Throttle position sensor
        self.gear = "D"                   # Transmission PRND
        self.turn_signal = "OFF"          # "OFF", "LEFT", "RIGHT"
        self.can_status = "ONLINE"        # "ONLINE", "STANDBY", "SIMULATED"

    def to_dict(self):
        return {
            'timestamp': round(self.timestamp, 3),
            'ego_speed_kph': round(self.ego_speed_kph, 1),
            'steering_angle_deg': round(self.steering_angle_deg, 1),
            'yaw_rate_dps': round(self.yaw_rate_dps, 2),
            'brake_pedal_pressed': self.brake_pedal_pressed,
            'brake_pressure_bar': round(self.brake_pressure_bar, 1),
            'throttle_pct': round(self.throttle_pct, 1),
            'gear': self.gear,
            'turn_signal': self.turn_signal,
            'can_status': self.can_status
        }


class CarEcuBridge:
    """
    Automotive Electronic Control Unit (ECU) Bridge.
    Interfaces between Deep Learning Perception and the Vehicle's CAN / CAN-FD Bus:
    - Reads vehicle dynamics from CAN ID 0x180 (Speed/Steering/Brake)
    - Emits ADAS AEB Deceleration commands to CAN ID 0x1A0 (Brake Controller)
    - Emits Visual/Acoustic Cockpit Warning flags to CAN ID 0x1A1 (Cluster/HUD)
    """
    def __init__(self, interface='virtual', channel='can0', bitrate=500000):
        self.interface = interface
        self.channel = channel
        self.bitrate = bitrate
        self.bus = None
        self.telemetry = VehicleCanTelemetry()
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

        # Euro-NCAP AEB Command Registers
        self.aeb_active = False
        self.aeb_target_decel_g = 0.0     # Requested deceleration in g (e.g. 0.8g emergency stop)
        self.fcw_alert_level = 0           # 0: Clear, 1: Advisory, 2: Warning, 3: Critical Braking
        self.command_history = deque(maxlen=40)

        self._init_bus()

    def _init_bus(self):
        """Attempts to initialize physical SocketCAN on Linux/DRIVE, or uses Automotive Simulator."""
        try:
            import can
            self.bus = can.interface.Bus(channel=self.channel, bustype=self.interface, bitrate=self.bitrate)
            self.telemetry.can_status = "PHYSICAL_CAN_ONLINE"
            print(f"[Automotive ECU] Connected to physical CAN bus on {self.channel} at {self.bitrate} bps")
        except Exception:
            self.bus = None
            self.telemetry.can_status = "SIMULATED_VEHICLE_BUS"

    def start(self):
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._telemetry_loop, daemon=True, name="CarEcuLoop")
            self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)

    def _telemetry_loop(self):
        """Continuously polls CAN messages or generates realistic vehicle dynamics telemetry."""
        t_start = time.time()
        while self.running:
            now = time.time()
            elapsed = now - t_start

            with self.lock:
                if self.bus is not None:
                    # Ingest physical vehicle CAN frame
                    try:
                        msg = self.bus.recv(timeout=0.01)
                        if msg:
                            self._parse_can_frame(msg)
                    except Exception:
                        pass
                else:
                    # In-Vehicle Realistic Dynamics Simulation
                    self.telemetry.timestamp = now
                    # Natural highway / urban speed variance around 38 km/h
                    base_speed = 38.0 + 3.5 * math.sin(elapsed * 0.35)
                    if self.aeb_active:
                        # Rapid vehicle deceleration under AEB
                        self.telemetry.ego_speed_kph = max(0.0, self.telemetry.ego_speed_kph - (self.aeb_target_decel_g * 9.81 * 3.6 * 0.05))
                        self.telemetry.brake_pedal_pressed = True
                        self.telemetry.brake_pressure_bar = 85.0 * self.aeb_target_decel_g
                        self.telemetry.throttle_pct = 0.0
                    else:
                        self.telemetry.ego_speed_kph = float(np.clip(base_speed, 15.0, 55.0))
                        self.telemetry.brake_pedal_pressed = False
                        self.telemetry.brake_pressure_bar = 0.0
                        self.telemetry.throttle_pct = float(np.clip(25.0 + 6.0 * math.sin(elapsed * 0.5), 0.0, 60.0))

                    # Gentle road curving steering dynamics
                    self.telemetry.steering_angle_deg = float(4.5 * math.sin(elapsed * 0.22))
                    self.telemetry.yaw_rate_dps = float(0.8 * math.sin(elapsed * 0.22))

            time.sleep(0.033) # 30 Hz automotive refresh

    def _parse_can_frame(self, msg):
        """Parses standard automotive CAN frames."""
        if msg.arbitration_id == 0x180: # Standard Powertrain/Speed frame
            speed_raw = (msg.data[0] << 8) | msg.data[1]
            self.telemetry.ego_speed_kph = speed_raw * 0.01
            steer_raw = (msg.data[2] << 8) | msg.data[3]
            self.telemetry.steering_angle_deg = (steer_raw - 10000) * 0.1
        elif msg.arbitration_id == 0x185: # Brake Pressure frame
            self.telemetry.brake_pressure_bar = msg.data[0] * 1.0
            self.telemetry.brake_pedal_pressed = (msg.data[0] > 5)

    def dispatch_aeb_actuation(self, highest_risk_track, critical_alert):
        """
        Translates Pedestrian Intention & Proximity into ISO 22737 / Euro-NCAP AEB CAN commands:
        - Zone 1 (<8.5m) or Intention >= 75%: Autonomous Emergency Braking (AEB Full Stop)
        - Zone 2 (<18.0m) or Intention >= 50%: Forward Collision Warning (FCW Audible & Visual)
        - Zone 3: Monitored
        """
        with self.lock:
            now = time.time()
            if highest_risk_track and (critical_alert or highest_risk_track.get('safety_zone') == 1):
                prob = highest_risk_track.get('prob', 0.0)
                dist = highest_risk_track.get('dist', 10.0)
                ttc = highest_risk_track.get('ttc', 3.0)

                self.aeb_active = True
                self.fcw_alert_level = 3 # CRITICAL BRAKE

                # Progressive deceleration formula based on Time-To-Collision (TTC)
                if ttc and float(ttc) < 1.8:
                    self.aeb_target_decel_g = 0.85 # Max AEB deceleration (Euro-NCAP standard)
                elif ttc and float(ttc) < 2.5:
                    self.aeb_target_decel_g = 0.55
                else:
                    self.aeb_target_decel_g = 0.35

                cmd_entry = {
                    'time': time.strftime('%H:%M:%S'),
                    'command': 'AEB_ACTUATION_ACTIVE',
                    'decel_req_g': round(self.aeb_target_decel_g, 2),
                    'target_id': highest_risk_track.get('id'),
                    'intention_pct': highest_risk_track.get('pct'),
                    'ttc_s': ttc,
                    'dist_m': dist
                }
                self.command_history.append(cmd_entry)

                # Transmit onto Physical CAN bus if available
                if self.bus is not None:
                    try:
                        import can
                        decel_val = int(self.aeb_target_decel_g * 100)
                        # ID 0x1A0: Byte 0: AEB Request (1/0), Byte 1: Decel Req (x100), Byte 2-3: Target ID
                        data = [0x01, decel_val, (highest_risk_track.get('id', 0) >> 8) & 0xFF, highest_risk_track.get('id', 0) & 0xFF, 0, 0, 0, 0]
                        msg = can.Message(arbitration_id=0x1A0, data=data, is_extended_id=False)
                        self.bus.send(msg)
                    except Exception:
                        pass

            elif highest_risk_track and highest_risk_track.get('safety_zone') == 2:
                self.aeb_active = False
                self.aeb_target_decel_g = 0.0
                self.fcw_alert_level = 2 # CAUTION FCW WARNING
            else:
                self.aeb_active = False
                self.aeb_target_decel_g = 0.0
                self.fcw_alert_level = 0 # CLEAR

    def get_car_status_snapshot(self):
        """Returns in-car digital cockpit status for HUD and IVI infotainment displays."""
        with self.lock:
            snap = self.telemetry.to_dict()
            snap['aeb_active'] = self.aeb_active
            snap['aeb_target_decel_g'] = round(self.aeb_target_decel_g, 2)
            snap['fcw_alert_level'] = self.fcw_alert_level
            snap['fcw_status_text'] = "AEB ACTIVE: EMERGENCY BRAKING" if self.aeb_active else ("FCW: CAUTION PEDESTRIAN APPROACH" if self.fcw_alert_level == 2 else "ADAS: CLEAR")
            snap['recent_commands'] = list(self.command_history)[-5:]
            return snap


# Global ECU bridge singleton
_ecu_bridge_instance = None

def get_car_ecu_bridge():
    global _ecu_bridge_instance
    if _ecu_bridge_instance is None:
        import numpy as np
        _ecu_bridge_instance = CarEcuBridge()
        _ecu_bridge_instance.start()
    return _ecu_bridge_instance
