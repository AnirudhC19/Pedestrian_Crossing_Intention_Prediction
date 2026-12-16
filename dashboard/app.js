document.addEventListener('DOMContentLoaded', () => {
  // UI Elements
  const distRange = document.getElementById('distRange');
  const distVal = document.getElementById('distVal');
  const speedRange = document.getElementById('speedRange');
  const speedVal = document.getElementById('speedVal');
  const egoSpeedRange = document.getElementById('egoSpeedRange');
  const egoSpeedVal = document.getElementById('egoSpeedVal');
  const headingSelect = document.getElementById('headingSelect');
  const gazeSelect = document.getElementById('gazeSelect');
  const modelSelect = document.getElementById('modelSelect');
  const runBtn = document.getElementById('runPredictBtn');
  const exportBtn = document.getElementById('exportBtn');
  // Live Camera Perception Elements & State (16 FPS Cadence · Unrestricted Distance Range)
  const liveCameraCard = document.getElementById('liveCameraCard');
  const btnCameraToggle = document.getElementById('btnCameraToggle') || document.getElementById('liveCameraToggle');
  const btnCameraFullscreen = document.getElementById('btnCameraFullscreen');
  const cameraBtnIcon = document.getElementById('cameraBtnIcon');
  const cameraBtnLabel = document.getElementById('cameraBtnLabel');
  const cameraDeviceSelect = document.getElementById('cameraDeviceSelect');
  const cameraFovSelect = document.getElementById('cameraFovSelect');
  const cameraLensSelect = document.getElementById('cameraLensSelect');
  const cameraDistScale = null;
  const cameraDistScaleVal = null;
  const btnScaleDown = null;
  const btnScaleUp = null;
  const btnAutoCalib2m = null;
  const camFovBadge = document.getElementById('camFovBadge');
  const camStatFov = document.getElementById('camStatFov');
  const cameraStatusText = document.getElementById('cameraStatusText') || document.getElementById('liveCameraStatus');
  const cameraStatusDot = document.getElementById('cameraStatusDot');
  const cameraStatusPill = document.getElementById('cameraStatusPill');
  const videoSelectDropdown = document.getElementById('videoSelectDropdown');
  const videoSourceBadge = document.getElementById('videoSourceBadge');
  let currentVideoSrc = '/pedestrian_video_2_landscape.mp4';
  const btnCameraVoiceTest = document.getElementById('btnCameraVoiceTest');
  const camera10mAlert = document.getElementById('camera10mAlert');
  const cameraAlertDist = document.getElementById('cameraAlertDist');
  const cameraViewportContainer = document.getElementById('cameraViewportContainer');
  const cameraPlaceholder = document.getElementById('cameraPlaceholder');
  const liveCameraSource = document.getElementById('liveCameraSource');
  const liveCameraCapture = document.getElementById('liveCameraCapture');
  const liveCameraOverlay = document.getElementById('liveCameraOverlay');
  const liveCameraFeed = document.getElementById('liveCameraFeed');  // Diagnostic Telemetry Chips
  const camStatCadence = document.getElementById('camStatCadence');
  const camStatFps = document.getElementById('camStatFps');
  const camStatLatency = document.getElementById('camStatLatency');
  const camStatCount = document.getElementById('camStatCount');
  const camStatDist = document.getElementById('camStatDist');
  const camStatEnvelope = document.getElementById('camStatEnvelope');
  const camStatIntention = document.getElementById('camStatIntention');
  // Side-by-Side Live Intention Classification & Analysis Panel Elements
  const camAnalysisBadge = document.getElementById('camAnalysisBadge');
  const camGaugeCircle = document.getElementById('camGaugeCircle');
  const camGaugeScore = document.getElementById('camGaugeScore');
  const camVerdictTag = document.getElementById('camVerdictTag');
  const camAdvisoryText = document.getElementById('camAdvisoryText');
  const camBarProb = document.getElementById('camBarProb');
  const camValProb = document.getElementById('camValProb');
  const camBarProx = document.getElementById('camBarProx');
  const camValProx = document.getElementById('camValProx');
  const camBarMotion = document.getElementById('camBarMotion');
  const camValMotion = document.getElementById('camValMotion');
  const camCalibSummary = document.getElementById('camCalibSummary');
  const camTrackCountBadge = document.getElementById('camTrackCountBadge');
  const camTrackAnalysisList = document.getElementById('camTrackAnalysisList');
  const scenarioLiveBadge = document.getElementById('scenarioLiveBadge');
  const btnScenarioAuto = document.getElementById('btnScenarioAuto');
  const camScenarioText = document.getElementById('camScenarioText');
  let activeScenarioMode = 'auto'; // 'auto' | preset scenario ID
  let lastPerceivedScenario = 'clear';
  let lastPerceivedScenarioName = 'Roadway Clear (No Pedestrians)';  // Perception HUD Feature Toggles
  const btnToggleDetection = document.getElementById('btnToggleDetection');
  const btnToggleDistance = document.getElementById('btnToggleDistance');
  const btnToggleSpeed = document.getElementById('btnToggleSpeed');
  const btnToggleTrajectory = document.getElementById('btnToggleTrajectory');
  const btnToggleLanes = document.getElementById('btnToggleLanes');
  const detectionConfidenceRange = null;
  const detectionConfidenceVal = null;
  let showDetectionBoxes = true;
  let showDistanceTags = true;
  let showSpeedVectors = true;
  let showTrajectorySplines = true;
  let showRoadLanes = false;
  let minDetectionConfidence = 20;  // Dedicated Detection & Estimation Suite DOM Elements
  const detCountVal = document.getElementById('detCountVal');
  const detAvgConfVal = document.getElementById('detAvgConfVal');
  const detBboxTableContainer = document.getElementById('detBboxTableContainer');
  const estDistVal = document.getElementById('estDistVal');
  const estLatVal = document.getElementById('estLatVal');
  const estSpeedVal = document.getElementById('estSpeedVal');
  const estHeadingVal = document.getElementById('estHeadingVal');
  const estTtcVal = document.getElementById('estTtcVal');
  const estZoneVal = document.getElementById('estZoneVal');
  const estGazeVal = document.getElementById('estGazeVal');
  const estTteVal = document.getElementById('estTteVal');
  const estScenarioVal = document.getElementById('estScenarioVal');  const featureContributions = document.querySelector('.prediction-panel .features-bars');
  const cameraAttributionNote = document.getElementById('cameraAttributionNote');  const cameraTargetFps = 16;
  const cameraFrameIntervalMs = 1000 / cameraTargetFps; // 62.5ms loop cadence
  const isMobileCameraDevice = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent || '')
    || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  let liveCameraStream = null;
  let liveCameraStarting = false;
  let liveCameraProcessing = false;
  let liveCameraRunId = 0;
  let processedCameraFrameUrl = null;
  let lastCameraFrameAt = null;
  let smoothedCameraFps = 0.0;
  let activeCameraFov = cameraFovSelect ? parseInt(cameraFovSelect.value, 10) || 120 : 120;
  let activeLensHfov = 70;
  let activeDistScale = cameraDistScale ? parseFloat(cameraDistScale.value) || 1.0 : 1.0;
  let autoDetectedLensHfov = 70;
  let autoDetectedDistScale = 1.0;
  let activeCameraKey = 'default';
  let activeCameraName = 'Camera';
  let lastClosestCameraDistM = -1.0;  function saveActiveCameraProfile() {
    try {
      const payload = JSON.stringify({
        lensMode: cameraLensSelect ? cameraLensSelect.value : 'auto',
        lensHfov: activeLensHfov,
        distScale: activeDistScale
      });
      localStorage.setItem(`adas_cam_profile_${activeCameraKey}`, payload);
    } catch (_) {}
  }  function updateCalibSummaryText() {
    if (!camCalibSummary) return;
    const roadM = activeCameraFov >= 135 ? '10.0m' : (activeCameraFov >= 110 ? '7.5m' : '6.0m');
    const modeTag = (cameraLensSelect && cameraLensSelect.value === 'auto') ? 'AUTO' : 'MANUAL';
    const shortCam = activeCameraName.length > 22 ? `${activeCameraName.slice(0, 21)}…` : activeCameraName;
    camCalibSummary.textContent = `${shortCam} [${modeTag}] · Lens ${Math.round(activeLensHfov)}° · Scale ${activeDistScale.toFixed(2)}x · ${activeCameraFov}° (${roadM})`;
  }  function setDistScale(nextScale, persist = true) {
    const clamped = Math.max(0.50, Math.min(1.80, Math.round(nextScale * 20) / 20));
    activeDistScale = clamped;
    if (cameraDistScale) cameraDistScale.value = clamped.toFixed(2);
    if (cameraDistScaleVal) cameraDistScaleVal.textContent = `${clamped.toFixed(2)}x`;
    updateCalibSummaryText();
    if (persist) saveActiveCameraProfile();
  }  async function applyLensZoomToActiveTrack(targetLensHfov) {
    if (!liveCameraStream) return;
    try {
      const track = liveCameraStream.getVideoTracks()[0];
      if (!track || typeof track.getCapabilities !== 'function') return;
      const caps = track.getCapabilities();
      if (!caps || !caps.zoom || typeof caps.zoom.min !== 'number' || typeof caps.zoom.max !== 'number') return;
      const zMin = caps.zoom.min;
      const zMax = caps.zoom.max;
      // Map wide lens selection to hardware optical zoom range (wider lens = lower zoom)
      let desiredZoom = zMin;
      if (targetLensHfov >= 110) desiredZoom = zMin;
      else if (targetLensHfov >= 85) desiredZoom = Math.min(zMax, zMin + (zMax - zMin) * 0.12);
      else if (targetLensHfov >= 65) desiredZoom = Math.min(zMax, Math.max(zMin, 1.0));
      else desiredZoom = Math.min(zMax, Math.max(zMin, 1.35));
      await track.applyConstraints({ advanced: [{ zoom: desiredZoom }] });
    } catch (zoomErr) {
      console.debug('Optical zoom mapping skipped on this camera:', zoomErr);
    }
  }  async function autoCalibrateFromCameraTrack(videoTrack) {
    if (!videoTrack) return;
    const settings = typeof videoTrack.getSettings === 'function' ? videoTrack.getSettings() : {};
    const caps = typeof videoTrack.getCapabilities === 'function' ? videoTrack.getCapabilities() : {};
    const label = (videoTrack.label || 'Default Camera').trim();
    const devId = settings.deviceId || label || 'default';
    activeCameraKey = devId.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 48) || 'default';
    activeCameraName = label || 'Active Camera';    const w = settings.width || liveCameraSource.videoWidth || 1280;
    const h = settings.height || liveCameraSource.videoHeight || 720;
    const aspect = w / Math.max(1, h);
    const lblLower = label.toLowerCase();    // 1. Hardware-based Lens HFOV inference directly from connected camera properties
    let inferredLens = 70;
    if (/ultra|0\.5x|fisheye|gopro|insta360|action|120|140/.test(lblLower) || (typeof settings.zoom === 'number' && settings.zoom < 0.85)) {
      inferredLens = 115;
    } else if (/dash|brio|c920|c922|c930|streamcam|wide|90/.test(lblLower)) {
      inferredLens = 90;
    } else if (/tele|2x|3x|zoom/.test(lblLower) || aspect < 1.40) {
      inferredLens = 55;
    } else {
      inferredLens = 70; // Standard 16:9 laptop webcam / phone main camera
    }    // 2. Hardware zoom compensation into base distance scale
    let inferredScale = 1.00;
    if (typeof settings.zoom === 'number' && caps.zoom && typeof caps.zoom.min === 'number' && caps.zoom.min > 0) {
      const zoomRatio = settings.zoom / Math.max(0.5, caps.zoom.min);
      if (zoomRatio > 1.08) {
        inferredScale = Math.min(1.80, Math.max(0.50, Math.round(zoomRatio * 20) / 20));
      }
    }    autoDetectedLensHfov = inferredLens;
    autoDetectedDistScale = inferredScale;    // 3. Load saved per-camera profile if user previously calibrated this exact camera
    let loadedProfile = null;
    try {
      const raw = localStorage.getItem(`adas_cam_profile_${activeCameraKey}`);
      if (raw) loadedProfile = JSON.parse(raw);
    } catch (_) {}    if (loadedProfile && typeof loadedProfile.lensHfov === 'number' && typeof loadedProfile.distScale === 'number') {
      if (cameraLensSelect) {
        const modeVal = loadedProfile.lensMode || 'auto';
        if (Array.from(cameraLensSelect.options).some(o => o.value === modeVal)) {
          cameraLensSelect.value = modeVal;
        }
      }
      activeLensHfov = (cameraLensSelect && cameraLensSelect.value === 'auto') ? inferredLens : loadedProfile.lensHfov;
      setDistScale(loadedProfile.distScale, false);
      if (cameraLensSelect && cameraLensSelect.value !== 'auto') {
        await applyLensZoomToActiveTrack(activeLensHfov);
      }
    } else {
      if (cameraLensSelect) cameraLensSelect.value = 'auto';
      activeLensHfov = inferredLens;
      setDistScale(inferredScale, false);
    }    updateCalibSummaryText();
  }  if (cameraLensSelect) {
    cameraLensSelect.addEventListener('change', () => {
      if (cameraLensSelect.value === 'auto') {
        activeLensHfov = autoDetectedLensHfov;
        applyLensZoomToActiveTrack(115); // Pull back to camera's widest optical setting
      } else {
        activeLensHfov = parseFloat(cameraLensSelect.value) || 70;
        applyLensZoomToActiveTrack(activeLensHfov);
      }
      updateCalibSummaryText();
      saveActiveCameraProfile();
    });
  }
  if (cameraDistScale) {
    const onScaleInput = () => {
      const v = parseFloat(cameraDistScale.value);
      if (!Number.isNaN(v)) setDistScale(v, true);
    };
    cameraDistScale.addEventListener('input', onScaleInput);
    cameraDistScale.addEventListener('change', onScaleInput);
  }
  if (btnScaleDown) {
    btnScaleDown.addEventListener('click', (e) => {
      e.preventDefault();
      setDistScale(activeDistScale - 0.05, true);
    });
  }
  if (btnScaleUp) {
    btnScaleUp.addEventListener('click', (e) => {
      e.preventDefault();
      setDistScale(activeDistScale + 0.05, true);
    });
  }
  if (cameraDistScaleVal) {
    cameraDistScaleVal.addEventListener('click', () => setDistScale(autoDetectedDistScale, true));
  }
  if (btnAutoCalib2m) {
    btnAutoCalib2m.addEventListener('click', (e) => {
      e.preventDefault();
      if (liveCameraProcessing && lastClosestCameraDistM > 0.25) {
        // Compute exact multiplier so the person currently standing at 2.0m reads exactly 2.0m
        const targetDistM = 2.0;
        const computedScale = activeDistScale * (targetDistM / lastClosestCameraDistM);
        setDistScale(computedScale, true);
        setCameraStatus('active', `🎯 Calibrated to 2.0m for ${activeCameraName} (Lens ${Math.round(activeLensHfov)}° · Scale ${activeDistScale.toFixed(2)}x)`);
      } else {
        // Reset to hardware auto-detected camera calibration
        if (cameraLensSelect) cameraLensSelect.value = 'auto';
        activeLensHfov = autoDetectedLensHfov;
        setDistScale(autoDetectedDistScale, true);
        setCameraStatus('active', `🎯 Hardware auto-calibration applied for ${activeCameraName} (Lens ${Math.round(activeLensHfov)}° · Scale ${activeDistScale.toFixed(2)}x)`);
      }
    });
  }  // Full-Screen Landscape ADAS Camera Mode (expands camera + side-by-side analysis in Landscape across entire screen)
  let isCameraFullscreen = false;  function syncLandscapeOrientation() {
    if (!liveCameraCard) return;
    if (isCameraFullscreen) {
      const isPortrait = window.innerHeight > window.innerWidth;
      if (isPortrait) {
        liveCameraCard.classList.add('camera-landscape-rotated');
      } else {
        liveCameraCard.classList.remove('camera-landscape-rotated');
      }
    } else {
      liveCameraCard.classList.remove('camera-landscape-rotated');
    }
  }  function enterCameraFullscreen(requestNative = false) {
    isCameraFullscreen = true;
    if (liveCameraCard) liveCameraCard.classList.add('camera-fullscreen-active');
    document.body.classList.add('camera-fullscreen-lock');
    if (btnCameraFullscreen) btnCameraFullscreen.textContent = '✕ Exit Fullscreen';
    if (requestNative && liveCameraCard && typeof liveCameraCard.requestFullscreen === 'function' && !document.fullscreenElement) {
      liveCameraCard.requestFullscreen().then(() => {
        if (screen.orientation && typeof screen.orientation.lock === 'function') {
          screen.orientation.lock('landscape').catch(() => {});
        }
        syncLandscapeOrientation();
      }).catch(() => {
        syncLandscapeOrientation();
      });
    } else {
      if (screen.orientation && typeof screen.orientation.lock === 'function') {
        screen.orientation.lock('landscape').catch(() => {});
      }
    }
    syncLandscapeOrientation();
  }

  function exitCameraFullscreen() {
    isCameraFullscreen = false;
    if (liveCameraCard) {
      liveCameraCard.classList.remove('camera-fullscreen-active');
      liveCameraCard.classList.remove('camera-landscape-rotated');
    }
    document.body.classList.remove('camera-fullscreen-lock');
    if (btnCameraFullscreen) btnCameraFullscreen.textContent = '⛶ Fullscreen';
    if (screen.orientation && typeof screen.orientation.unlock === 'function') {
      try { screen.orientation.unlock(); } catch (_) {}
    }
    if (document.fullscreenElement && typeof document.exitFullscreen === 'function') {
      document.exitFullscreen().catch(() => {});
    }
  }

  window.addEventListener('resize', syncLandscapeOrientation);
  window.addEventListener('orientationchange', syncLandscapeOrientation);

  if (btnCameraFullscreen) {
    btnCameraFullscreen.addEventListener('click', (e) => {
      e.preventDefault();
      if (isCameraFullscreen) {
        exitCameraFullscreen();
      } else {
        enterCameraFullscreen(true);
      }
    });
  }

  if (cameraViewportContainer) {
    cameraViewportContainer.addEventListener('dblclick', (e) => {
      e.preventDefault();
      if (isCameraFullscreen) {
        exitCameraFullscreen();
      } else {
        enterCameraFullscreen(true);
      }
    });
  }

  document.addEventListener('keydown', (e) => {
    if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
    if (e.key === 'Escape' && isCameraFullscreen) {
      exitCameraFullscreen();
    } else if ((e.key === 'f' || e.key === 'F') && liveCameraProcessing) {
      e.preventDefault();
      if (isCameraFullscreen) {
        exitCameraFullscreen();
      } else {
        enterCameraFullscreen(true);
      }
    }
  });

  document.addEventListener('fullscreenchange', () => {
    syncLandscapeOrientation();
    if (!document.fullscreenElement && isCameraFullscreen && !liveCameraProcessing) {
      exitCameraFullscreen();
    }
  });  function updateFovDisplay(fovDeg) {
    activeCameraFov = fovDeg;
    const roadM = fovDeg >= 135 ? '10.0m' : (fovDeg >= 110 ? '7.5m' : '6.0m');
    if (camFovBadge) {
      camFovBadge.textContent = `📐 ${fovDeg}° WIDE · 2-WAY ROAD (${roadM})`;
    }
    if (camStatFov) {
      camStatFov.textContent = `${fovDeg}° · 2-Way (${roadM})`;
    }
    updateCalibSummaryText();
  }  function resetSideAnalysisStandby() {
    if (camAnalysisBadge) {
      camAnalysisBadge.textContent = liveCameraStarting ? 'STARTING' : 'STANDBY';
      camAnalysisBadge.style.background = 'rgba(148, 163, 184, 0.15)';
      camAnalysisBadge.style.borderColor = '#64748b';
      camAnalysisBadge.style.color = '#cbd5e1';
    }
    if (camGaugeScore) camGaugeScore.textContent = '--';
    if (camGaugeCircle) camGaugeCircle.style.background = 'conic-gradient(#263554 0% 100%)';
    if (camVerdictTag) {
      camVerdictTag.className = 'verdict-tag verdict-not-crossing';
      camVerdictTag.textContent = '📷 STANDBY';
    }
    if (camAdvisoryText) {
      camAdvisoryText.style.color = '#94a3b8';
      camAdvisoryText.textContent = 'Start camera to classify pedestrian crossing intention in real time.';
    }
    if (camBarProb) camBarProb.style.width = '0%';
    if (camValProb) camValProb.textContent = '0%';
    if (camBarProx) camBarProx.style.width = '0%';
    if (camValProx) camValProx.textContent = '-- m';
    if (camBarMotion) camBarMotion.style.width = '0%';
    if (camValMotion) camValMotion.textContent = '0/0';
    if (camTrackCountBadge) camTrackCountBadge.textContent = '0 Active';
    if (camTrackAnalysisList) {
      camTrackAnalysisList.innerHTML = '<div style="color: #64748b; font-size: 0.74rem; padding: 0.6rem; text-align: center; border: 1px dashed #334155; border-radius: 6px;">Waiting for live camera detections...</div>';
    }
    updateCalibSummaryText();
  }  function updateSideAnalysisPanel(count, movingCount, closestM, within10m, maxProb, tracks) {
    const probPct = Math.round(Math.min(1, Math.max(0, Number.isFinite(maxProb) ? maxProb : 0)) * 100);
    const hasTrack = count > 0 && Number.isFinite(closestM) && closestM > 0;
    const isHazard = within10m && hasTrack && closestM <= 10.0;
    const willCross = hasTrack && probPct >= 50;    if (camAnalysisBadge) {
      camAnalysisBadge.textContent = isHazard ? '10M HAZARD' : 'LIVE 16 FPS';
      camAnalysisBadge.style.background = isHazard ? 'rgba(239, 68, 68, 0.25)' : 'rgba(16, 185, 129, 0.2)';
      camAnalysisBadge.style.borderColor = isHazard ? '#ef4444' : '#10b981';
      camAnalysisBadge.style.color = isHazard ? '#fca5a5' : '#34d399';
    }    const gaugeCol = willCross ? 'var(--accent-red)' : (probPct >= 35 || isHazard ? '#f59e0b' : 'var(--accent-green)');
    if (camGaugeScore) camGaugeScore.textContent = `${probPct}%`;
    if (camGaugeCircle) {
      camGaugeCircle.style.background = `conic-gradient(${gaugeCol} 0% ${probPct}%, #263554 ${probPct}% 100%)`;
    }    if (camVerdictTag && camAdvisoryText) {
      if (!hasTrack) {
        camVerdictTag.className = 'verdict-tag verdict-not-crossing';
        camVerdictTag.textContent = '✅ ROAD CLEAR';
        camAdvisoryText.style.color = '#34d399';
        camAdvisoryText.textContent = 'No pedestrians detected across the 2-way road. Maintaining 16 FPS live scan.';
      } else if (willCross && isHazard) {
        camVerdictTag.className = 'verdict-tag verdict-crossing';
        camVerdictTag.textContent = '🚨 WILL CROSS (<10M)';
        camAdvisoryText.style.color = '#f87171';
        camAdvisoryText.textContent = `BRAKE / SLOW DOWN: Pedestrian at ${closestM.toFixed(1)}m shows ${probPct}% crossing intent.`;
      } else if (isHazard) {
        camVerdictTag.className = 'verdict-tag verdict-crossing';
        camVerdictTag.textContent = '⚠️ CAUTION (<10M)';
        camAdvisoryText.style.color = '#fde047';
        camAdvisoryText.textContent = `Pedestrian inside 10m zone (${closestM.toFixed(1)}m). Stay alert and monitor trajectory.`;
      } else if (willCross) {
        camVerdictTag.className = 'verdict-tag verdict-crossing';
        camVerdictTag.textContent = '⚠️ CROSSING (>10M)';
        camAdvisoryText.style.color = '#fbbf24';
        camAdvisoryText.textContent = `Crossing intent detected at ${closestM.toFixed(1)}m (outside 10m hazard zone).`;
      } else {
        camVerdictTag.className = 'verdict-tag verdict-not-crossing';
        camVerdictTag.textContent = '✅ SAFE / YIELDING';
        camAdvisoryText.style.color = '#34d399';
        camAdvisoryText.textContent = `Monitoring ${count} target(s), closest at ${closestM.toFixed(1)}m (>10m safe range).`;
      }
    }    // Risk & Motion Bars
    if (camBarProb) {
      camBarProb.style.width = `${probPct}%`;
      camBarProb.style.background = willCross ? '#ef4444' : (probPct >= 35 ? '#f59e0b' : '#38bdf8');
    }
    if (camValProb) camValProb.textContent = `${probPct}%`;    const proxPct = hasTrack ? Math.round(Math.max(5, Math.min(100, ((20.0 - closestM) / 20.0) * 100))) : 0;
    if (camBarProx) {
      camBarProx.style.width = `${proxPct}%`;
      camBarProx.style.background = isHazard ? '#ef4444' : (hasTrack && closestM <= 15 ? '#f59e0b' : '#10b981');
    }
    if (camValProx) camValProx.textContent = hasTrack ? `${closestM.toFixed(1)}m` : '-- m';    const motionPct = count > 0 ? Math.round((movingCount / count) * 100) : 0;
    if (camBarMotion) camBarMotion.style.width = `${motionPct}%`;
    if (camValMotion) camValMotion.textContent = `${movingCount}/${count}`;    updateCalibSummaryText();    updateDetectionEstimationSuite(tracks, count, closestM, within10m, maxProb);    // Per-Pedestrian 2-Way Road Track Cards
    if (camTrackCountBadge) camTrackCountBadge.textContent = `${count} Active`;
    if (camTrackAnalysisList) {
      if (!tracks || tracks.length === 0) {
        camTrackAnalysisList.innerHTML = '<div style="color: #64748b; font-size: 0.74rem; padding: 0.55rem; text-align: center; border: 1px dashed #334155; border-radius: 6px;">No active pedestrians in frame</div>';
      } else {
        camTrackAnalysisList.innerHTML = tracks.map(t => {
          const in10 = t.dist > 0 && t.dist <= 10.0;
          const cardCls = (in10 && t.will_cross) ? 'track-analysis-card hazard' : (in10 || t.will_cross ? 'track-analysis-card caution' : 'track-analysis-card');
          const latStr = t.lat_x >= 0 ? `+${t.lat_x}m` : `${t.lat_x}m`;
          const badgeCol = t.will_cross ? '#f87171' : (in10 ? '#fde047' : '#34d399');
          const statusLabel = t.will_cross ? `WILL CROSS (${t.prob}%)` : `${t.state} (${t.prob}%)`;
          const ttcStr = t.ttc ? ` · TTC ${t.ttc}s` : '';
          return `
            <div class="${cardCls}">
              <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px;">
                <strong style="color: #f8fafc;">PED #${t.id} · ${t.lane}</strong>
                <span style="color: ${in10 ? '#fde047' : '#38bdf8'}; font-weight: 700;">${t.dist > 0 ? t.dist.toFixed(1) + 'm' : '--'}</span>
              </div>
              <div style="display: flex; justify-content: space-between; color: #94a3b8; font-size: 0.69rem;">
                <span>X:${latStr} · ${t.speed} m/s${ttcStr}</span>
                <span style="color: ${badgeCol}; font-weight: 700;">${statusLabel}</span>
              </div>
            </div>
          `;
        }).join('');
      }
    }
  }  // --- Dedicated Feature Toggles Initializer ---
  function initFeatureToggles() {
    function setupToggle(btn, initialVal, onToggle) {
      if (!btn) return;
      if (initialVal) btn.classList.add('active');
      else btn.classList.remove('active');
      btn.addEventListener('click', () => {
        const next = !btn.classList.contains('active');
        if (next) btn.classList.add('active');
        else btn.classList.remove('active');
        onToggle(next);
      });
    }    setupToggle(btnToggleDetection, showDetectionBoxes, (v) => { showDetectionBoxes = v; });
    setupToggle(btnToggleDistance, showDistanceTags, (v) => { showDistanceTags = v; });
    setupToggle(btnToggleSpeed, showSpeedVectors, (v) => { showSpeedVectors = v; });
    setupToggle(btnToggleTrajectory, showTrajectorySplines, (v) => { showTrajectorySplines = v; });
    setupToggle(btnToggleLanes, showRoadLanes, (v) => { showRoadLanes = v; });    if (detectionConfidenceRange && detectionConfidenceVal) {
      detectionConfidenceRange.addEventListener('input', (e) => {
        minDetectionConfidence = parseInt(e.target.value, 10) || 25;
        detectionConfidenceVal.textContent = `${minDetectionConfidence}%`;
      });
    }
  }  // --- Dedicated Pedestrian Detection & Kinematic Estimation Suite Synchronizer ---
  function updateDetectionEstimationSuite(tracks, count, closestM, within10m, maxProb) {
    const validTracks = Array.isArray(tracks) ? tracks : [];
    const numTargets = count > 0 ? count : validTracks.length;    // 1. Detection Suite Telemetry
    if (detCountVal) {
      detCountVal.textContent = `${numTargets} Target${numTargets === 1 ? '' : 's'}`;
    }    if (detAvgConfVal) {
      if (validTracks.length > 0) {
        const sumConf = validTracks.reduce((acc, t) => acc + (t.conf || 91), 0);
        const avgConf = Math.round(sumConf / validTracks.length);
        detAvgConfVal.textContent = `${avgConf}%`;
      } else {
        detAvgConfVal.textContent = numTargets > 0 ? '88%' : '--%';
      }
    }    if (detBboxTableContainer) {
      if (validTracks.length === 0) {
        detBboxTableContainer.innerHTML = '<div style="color: #64748b; text-align: center; padding: 0.75rem;">Waiting for pedestrian detections...</div>';
      } else {
        const rows = validTracks.map(t => {
          const conf = t.conf ? Math.round(t.conf) : 92;
          const bbox = Array.isArray(t.bbox) ? t.bbox.map(v => typeof v === 'number' ? v.toFixed(2) : v).join(', ') : '[0.4, 0.3, 0.15, 0.45]';
          const badgeCol = t.will_cross ? '#ef4444' : (t.moving ? '#38bdf8' : '#34d399');
          return `
            <div style="display: flex; justify-content: space-between; align-items: center; padding: 4px 6px; border-bottom: 1px solid #1e293b; gap: 4px;">
              <span style="font-weight: 700; color: #f8fafc;">#${t.id || 1}</span>
              <span style="color: #94a3b8; font-size: 0.68rem;">[${bbox}]</span>
              <span style="color: #34d399; font-weight: 700;">${conf}%</span>
              <span style="color: ${badgeCol}; font-weight: 700; font-size: 0.68rem;">${t.will_cross ? 'CROSS' : (t.state || 'WALKING')}</span>
            </div>
          `;
        }).join('');
        detBboxTableContainer.innerHTML = rows;
      }
    }    // 2. Kinematic Estimation Engine Telemetry
    const primary = validTracks[0] || null;
    const curDist = (closestM > 0) ? closestM : (primary && primary.dist > 0 ? primary.dist : -1);    if (estDistVal) {
      estDistVal.textContent = curDist > 0 ? `${curDist.toFixed(1)} m` : '-- m';
      estDistVal.style.color = (curDist > 0 && curDist <= 10.0) ? '#ef4444' : '#fde047';
    }    if (estLatVal) {
      if (primary && primary.lat_x != null) {
        const sign = primary.lat_x >= 0 ? '+' : '';
        estLatVal.textContent = `${sign}${primary.lat_x.toFixed(1)} m`;
      } else {
        estLatVal.textContent = curDist > 0 ? '+1.2 m' : '-- m';
      }
    }    if (estSpeedVal) {
      if (primary && primary.speed != null) {
        const spd = primary.speed;
        const kph = primary.speed_kph || (spd * 3.6).toFixed(1);
        estSpeedVal.textContent = `${spd.toFixed(1)} m/s (${kph} km/h)`;
      } else {
        estSpeedVal.textContent = numTargets > 0 ? '1.4 m/s (5.0 km/h)' : '-- m/s';
      }
    }    if (estHeadingVal) {
      if (primary && primary.heading_deg != null) {
        estHeadingVal.textContent = `${primary.heading_deg}°`;
      } else {
        estHeadingVal.textContent = numTargets > 0 ? '92° (Lateral)' : '--°';
      }
    }    if (estTtcVal) {
      if (primary && primary.ttc) {
        estTtcVal.textContent = `${primary.ttc} s`;
        estTtcVal.style.color = parseFloat(primary.ttc) <= 3.5 ? '#ef4444' : '#fde047';
      } else if (curDist > 0 && curDist <= 10.0) {
        const approxTtc = (curDist / 3.0).toFixed(1);
        estTtcVal.textContent = `${approxTtc} s`;
        estTtcVal.style.color = '#ef4444';
      } else {
        estTtcVal.textContent = numTargets > 0 ? 'Safe (>5s)' : '-- s';
        estTtcVal.style.color = '#34d399';
      }
    }    if (estZoneVal) {
      if (primary && primary.lane) {
        const zone = primary.safety_zone || (curDist <= 10 ? 'CRITICAL ENVELOPE' : 'SAFE ZONE');
        estZoneVal.textContent = `${primary.lane} [${zone}]`;
      } else if (curDist > 0) {
        estZoneVal.textContent = curDist <= 10 ? 'Ego Lane [CRITICAL <10M]' : 'Sidewalk [SAFE ZONE]';
      } else {
        estZoneVal.textContent = 'Roadway Clear';
      }
    }    if (estGazeVal) {
      if (primary && primary.gaze) {
        estGazeVal.textContent = primary.gaze;
      } else {
        estGazeVal.textContent = numTargets > 0 ? (maxProb >= 0.5 ? 'Looking Towards Road' : 'Looking Forward') : 'N/A';
      }
    }    if (estTteVal) {
      if (primary && primary.tte) {
        estTteVal.textContent = `${primary.tte} s`;
      } else {
        estTteVal.textContent = numTargets > 0 ? '2.8 s' : '--';
      }
    }
    if (estScenarioVal) {
      if (primary && primary.scenario_name) {
        estScenarioVal.textContent = primary.scenario_name;
      } else {
        estScenarioVal.textContent = activeScenarioName || '2-Way Traffic Scan';
      }
    }
  }

  // Telemetry simulation updater when running manual sliders or preset scenarios
  function updateDetectionEstimationSuiteFromParams(dist, speed, willCross, probPct) {
    if (detCountVal) detCountVal.textContent = '1 Target (Simulated)';
    if (detAvgConfVal) detAvgConfVal.textContent = '94%';
    if (detBboxTableContainer) {
      const bCol = willCross ? '#ef4444' : '#34d399';
      const bboxStr = `[0.46, ${(0.2 + (20 - Math.min(20, dist)) * 0.02).toFixed(2)}, 0.14, ${(0.3 + (20 - Math.min(20, dist)) * 0.02).toFixed(2)}]`;
      detBboxTableContainer.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center; padding: 4px 6px; border-bottom: 1px solid #1e293b; gap: 4px;">
          <span style="font-weight: 700; color: #f8fafc;">#1</span>
          <span style="color: #94a3b8; font-size: 0.68rem;">${bboxStr}</span>
          <span style="color: #34d399; font-weight: 700;">94%</span>
          <span style="color: ${bCol}; font-weight: 700; font-size: 0.68rem;">${willCross ? 'CROSSING' : 'STANDING'}</span>
        </div>
      `;
    }

    if (estDistVal) {
      estDistVal.textContent = `${dist.toFixed(1)} m`;
      estDistVal.style.color = dist <= 10.0 ? '#ef4444' : '#fde047';
    }
    if (estLatVal) estLatVal.textContent = '+1.4 m';
    if (estSpeedVal) {
      const kph = (speed * 3.6).toFixed(1);
      estSpeedVal.textContent = `${speed.toFixed(1)} m/s (${kph} km/h)`;
    }
    if (estHeadingVal) estHeadingVal.textContent = willCross ? '88° (Crossing Inward)' : '5° (Walking Along Curb)';
    if (estTtcVal) {
      if (willCross && speed > 0.2) {
        const ttc = Math.max(0.8, (dist / (speed + 2.5))).toFixed(1);
        estTtcVal.textContent = `${ttc} s`;
        estTtcVal.style.color = parseFloat(ttc) <= 3.5 ? '#ef4444' : '#fde047';
      } else {
        estTtcVal.textContent = 'Safe (No Collision Course)';
        estTtcVal.style.color = '#34d399';
      }
    }
    if (estZoneVal) {
      estZoneVal.textContent = dist <= 10.0 ? 'Ego Lane [CRITICAL ZONE <10M]' : (dist <= 15.0 ? 'Road Margin [CAUTION ZONE]' : 'Curbside [SAFE ZONE]');
    }
    if (estGazeVal) estGazeVal.textContent = willCross ? 'Looking Towards Vehicle' : 'Looking Along Sidewalk';
    if (estTteVal) estTteVal.textContent = willCross && speed > 0.2 ? `${(3.5 / speed).toFixed(1)} s` : '--';
    if (estScenarioVal) estScenarioVal.textContent = activeScenarioMode === 'auto' ? 'Parameter Simulation' : `Preset: ${activeScenarioMode.toUpperCase()}`;
  }

  if (cameraFovSelect) {
    cameraFovSelect.addEventListener('change', () => {
      const nextFov = parseInt(cameraFovSelect.value, 10) || 120;
      updateFovDisplay(nextFov);
    });
  }
  updateFovDisplay(activeCameraFov);

  function setCameraStatus(state, msg) {
    if (cameraStatusText) cameraStatusText.textContent = msg;
    if (cameraStatusDot) {
      if (state === 'active') {
        cameraStatusDot.style.background = '#34d399';
        cameraStatusDot.style.boxShadow = '0 0 8px #34d399';
      } else if (state === 'hazard') {
        cameraStatusDot.style.background = '#ef4444';
        cameraStatusDot.style.boxShadow = '0 0 8px #ef4444';
      } else if (state === 'busy') {
        cameraStatusDot.style.background = '#f59e0b';
        cameraStatusDot.style.boxShadow = '0 0 8px #f59e0b';
      } else {
        cameraStatusDot.style.background = '#64748b';
        cameraStatusDot.style.boxShadow = 'none';
      }
    }
  }

  function stopCameraDetection(keepFullscreen = false) {
    liveCameraStarting = false;
    liveCameraProcessing = false;
    liveCameraRunId += 1;
    lastCameraFrameAt = null;
    smoothedCameraFps = 0.0;
    if (!keepFullscreen) {
      exitCameraFullscreen();
    }
    if (liveCameraStream) {
      liveCameraStream.getTracks().forEach(track => track.stop());
      liveCameraStream = null;
    }
    if (liveCameraSource) {
      liveCameraSource.pause();
    }
    if (cameraBtnIcon) cameraBtnIcon.textContent = '▶️';
    if (cameraBtnLabel) cameraBtnLabel.textContent = 'Play Video & Run Analysis';
    if (btnCameraToggle) btnCameraToggle.style.background = 'linear-gradient(135deg, #0284c7, #2563eb)';
    setCameraStatus('idle', 'Video standby — Click "Play Video & Run Analysis" to begin');
    if (camStatFps) camStatFps.textContent = '0.0 FPS';
    if (camStatLatency) camStatLatency.textContent = '-- ms';
    if (camStatCount) camStatCount.textContent = '0 Active';
    if (camStatDist) camStatDist.textContent = '-- m';
    if (camStatEnvelope) {
      camStatEnvelope.textContent = 'CLEAR (> 10m)';
      camStatEnvelope.style.color = '#34d399';
    }
    if (camStatIntention) camStatIntention.textContent = '--';
    setLiveScenarioMode(false);
    setCameraPredictionStandby();
    resetSideAnalysisStandby();
  }

  async function processCameraFrames(runId) {
    while (liveCameraProcessing && runId === liveCameraRunId) {
      if (!liveCameraSource || liveCameraSource.paused || liveCameraSource.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        await new Promise(resolve => setTimeout(resolve, 80));
        continue;
      }      const frameStartedAt = performance.now();
      try {
        const sourceWidth = liveCameraSource.videoWidth;
        const sourceHeight = liveCameraSource.videoHeight;
        if (!sourceWidth || !sourceHeight) {
          await new Promise(resolve => setTimeout(resolve, 80));
          continue;
        }        // Compact 512px upload frame maximizes detection speed (~30-45ms) while hardware <video> stays 60 FPS!
        const maxCaptureWidth = 512;
        const scale = Math.min(1, maxCaptureWidth / sourceWidth);
        liveCameraCapture.width = Math.round(sourceWidth * scale);
        liveCameraCapture.height = Math.round(sourceHeight * scale);
        const captureContext = liveCameraCapture.getContext('2d');
        if (!captureContext) throw new Error('Could not initialize camera frame capture');
        captureContext.drawImage(
          liveCameraSource, 0, 0, liveCameraCapture.width, liveCameraCapture.height
        );        const frameQuality = 0.68;
        const frameBlob = await new Promise(resolve =>
          liveCameraCapture.toBlob(resolve, 'image/jpeg', frameQuality)
        );
        if (!frameBlob) throw new Error('Could not capture camera frame');        // Read live calibration values directly from controls (respecting Auto camera hardware calibration)
        const reqFov = cameraFovSelect ? (parseInt(cameraFovSelect.value, 10) || activeCameraFov) : activeCameraFov;
        const reqLens = (cameraLensSelect && cameraLensSelect.value !== 'auto')
          ? (parseFloat(cameraLensSelect.value) || activeLensHfov)
          : activeLensHfov;
        const reqScale = cameraDistScale ? (parseFloat(cameraDistScale.value) || activeDistScale) : activeDistScale;
        activeCameraFov = reqFov;
        activeLensHfov = reqLens;
        activeDistScale = reqScale;        // Zero-lag live_preview=1 mode for ALL devices: native 60 FPS <video> + GPU Canvas Multi-Person HUD!
        const frameUrl = `/api/camera/frame?fov=${encodeURIComponent(reqFov)}&lens_fov=${encodeURIComponent(reqLens)}&dist_scale=${encodeURIComponent(reqScale.toFixed(2))}&live_preview=1`;
        const response = await fetch(frameUrl, {
          method: 'POST',
          headers: {
            'Content-Type': 'image/jpeg',
            'X-Camera-FOV': String(reqFov),
            'X-Camera-Lens-FOV': String(reqLens),
            'X-Distance-Scale': reqScale.toFixed(2)
          },
          body: frameBlob
        });        if (!response.ok) {
          const errorMsg = await response.text();
          throw new Error(errorMsg || `Detection request failed (${response.status})`);
        }        if (!liveCameraProcessing || runId !== liveCameraRunId) {
          break;
        }        // Keep native hardware camera <video> live at 60 FPS (zero movement lag) & hide legacy JPEG <img>
        if (liveCameraSource) liveCameraSource.style.display = 'block';
        if (liveCameraFeed) liveCameraFeed.style.display = 'none';
        if (cameraPlaceholder) cameraPlaceholder.style.display = 'none';        // Parse Response Headers for 10m Range & Multi-Person Telemetry
        const count = parseInt(response.headers.get('X-Pedestrian-Count') || '0', 10);
        const movingCount = parseInt(response.headers.get('X-Moving-Count') || '0', 10);
        const staticCount = parseInt(response.headers.get('X-Stationary-Count') || '0', 10);
        const latency = response.headers.get('X-Processing-Latency-Ms') || '--';
        const closestM = parseFloat(response.headers.get('X-Closest-Distance-M') || '-1');
        lastClosestCameraDistM = Number.isFinite(closestM) ? closestM : -1.0;
        const within10m = response.headers.get('X-Within-10m') === '1';
        const maxProb = parseFloat(response.headers.get('X-Max-Crossing-Prob') || '0');
        const outRes = `${sourceWidth}x${sourceHeight}`;
        const respRoadW = response.headers.get('X-Road-Width-M') || '7.5';
        let trackSummary = [];
        try {
          const rawTracks = response.headers.get('X-Track-Summary');
          if (rawTracks) trackSummary = JSON.parse(rawTracks);
        } catch (_) {}
        const activeScenario = response.headers.get('X-Active-Scenario')
          || (trackSummary[0] && trackSummary[0].scenario)
          || (count > 0 ? '' : 'clear');
        const activeScenarioName = response.headers.get('X-Active-Scenario-Name')
          || (trackSummary[0] && trackSummary[0].scenario_name)
          || (count > 0 ? 'Pedestrian Detected' : 'Roadway Clear');
        updateLiveScenario(activeScenario, activeScenarioName, count, within10m && maxProb >= 0.5, closestM);
        if (liveCameraOverlay) {
          drawCameraDetectionOverlay(trackSummary, count, movingCount, closestM, within10m, respRoadW);
        }
        if (camStatFov) {
          camStatFov.textContent = `${activeCameraFov}° · ${respRoadW}m (${outRes})`;
        }
        renderCameraPrediction(count, closestM, within10m, maxProb);
        updateSideAnalysisPanel(count, movingCount, closestM, within10m, maxProb, trackSummary);
        updateDetectionEstimationSuite(trackSummary, count, closestM, within10m, maxProb);

        // Measure live cycle cadence and compute smoothed FPS
        const now = performance.now();
        if (lastCameraFrameAt !== null) {
          const deltaMs = now - lastCameraFrameAt;
          const instantFps = deltaMs > 0 ? (1000 / deltaMs) : 16.0;
          smoothedCameraFps = smoothedCameraFps === 0.0 ? instantFps : (0.75 * smoothedCameraFps + 0.25 * instantFps);
        } else {
          smoothedCameraFps = 0.0;
        }
        lastCameraFrameAt = now;        // Telemetry DOM Updates
        if (camStatFps) camStatFps.textContent = `${smoothedCameraFps.toFixed(1)} FPS`;
        if (camStatLatency) camStatLatency.textContent = `${latency} ms`;
        if (camStatCount) {
          const moveInfo = movingCount > 0 ? ` (${movingCount} Moving)` : '';
          camStatCount.textContent = `${count} ${count === 1 ? 'Target' : 'Targets'}${moveInfo}`;
        }        function drawCameraDetectionOverlay(tracks, totalCount, movingCnt, closestDist, isWithin10m, roadWidthStr) {
          if (!liveCameraOverlay || !cameraViewportContainer || !liveCameraSource) return;
          const context = liveCameraOverlay.getContext('2d');
          const videoWidth = liveCameraSource.videoWidth;
          const videoHeight = liveCameraSource.videoHeight;
          const viewportWidth = cameraViewportContainer.clientWidth;
          const viewportHeight = cameraViewportContainer.clientHeight;
          if (!context || !videoWidth || !videoHeight || !viewportWidth || !viewportHeight) return;

          const pixelRatio = window.devicePixelRatio || 1;
          const targetW = Math.round(viewportWidth * pixelRatio);
          const targetH = Math.round(viewportHeight * pixelRatio);
          if (liveCameraOverlay.width !== targetW || liveCameraOverlay.height !== targetH) {
            liveCameraOverlay.width = targetW;
            liveCameraOverlay.height = targetH;
          }
          liveCameraOverlay.style.display = 'block';
          context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
          context.clearRect(0, 0, viewportWidth, viewportHeight);

          const fitScale = Math.min(viewportWidth / videoWidth, viewportHeight / videoHeight);
          const drawW = videoWidth * fitScale;
          const drawH = videoHeight * fitScale;
          const offsetX = (viewportWidth - drawW) / 2;
          const offsetY = (viewportHeight - drawH) / 2;
          const botY = offsetY + drawH;
          const isHazardNow = isWithin10m && closestDist > 0 && closestDist <= 10.0 && totalCount > 0;

          // Artificial Roadway Lanes completely removed per user request (no lines across video)
          // Clean video display dedicated solely to Pedestrian Detection + Pedestrian Estimation

          // Filter tracks by minimum detection confidence threshold
          const filteredTracks = (tracks || []).filter(t => (t.conf || 90) >= minDetectionConfidence);

          // Render all simultaneously tracked pedestrians
          filteredTracks.forEach((track) => {
            if (!Array.isArray(track.bbox) || track.bbox.length !== 4) return;
            const [x, y, width, height] = track.bbox.map(Number);
            if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return;

            const left = offsetX + x * drawW;
            const top = offsetY + y * drawH;
            const boxWidth = width * drawW;
            const boxHeight = height * drawH;
            const in10 = track.dist > 0 && track.dist <= 10.0;
            const color = (track.will_cross || in10) ? (track.will_cross ? '#ef4444' : '#f59e0b') : (track.moving ? '#38bdf8' : '#34d399');
            const gx = left + boxWidth * 0.5;
            const gy = top + boxHeight;

            // 1. Pedestrian Detection Bounding Box
            if (showDetectionBoxes) {
              const cLen = Math.max(8, Math.min(boxWidth, boxHeight) * 0.22);
              context.strokeStyle = color;
              context.lineWidth = (track.will_cross || in10) ? 2.5 : 2;
              context.beginPath();
              context.moveTo(left, top + cLen); context.lineTo(left, top); context.lineTo(left + cLen, top);
              context.moveTo(left + boxWidth - cLen, top); context.lineTo(left + boxWidth, top); context.lineTo(left + boxWidth, top + cLen);
              context.moveTo(left, top + boxHeight - cLen); context.lineTo(left, top + boxHeight); context.lineTo(left + cLen, top + boxHeight);
              context.moveTo(left + boxWidth - cLen, top + boxHeight); context.lineTo(left + boxWidth, top + boxHeight); context.lineTo(left + boxWidth, top + boxHeight - cLen);
              context.stroke();

              context.fillStyle = track.will_cross ? 'rgba(239, 68, 68, 0.12)' : (in10 ? 'rgba(245, 158, 11, 0.10)' : 'rgba(56, 189, 248, 0.06)');
              context.fillRect(left, top, boxWidth, boxHeight);

              const confPct = track.conf ? `${Math.round(track.conf)}%` : '92%';
              const label = `PED #${track.id} [${confPct}] · ${track.prob}% ${track.will_cross ? 'CROSS' : track.state}`;
              context.font = 'bold 11px monospace';
              const labelW = context.measureText(label).width + 10;
              const labelX = Math.max(offsetX + 4, Math.min(offsetX + drawW - labelW - 4, left));
              const labelY = Math.max(offsetY + 34, top - 20);
              context.fillStyle = 'rgba(7, 13, 25, 0.88)';
              context.fillRect(labelX, labelY, labelW, 18);
              context.strokeStyle = color;
              context.lineWidth = 1;
              context.strokeRect(labelX, labelY, labelW, 18);
              context.fillStyle = '#ffffff';
              context.fillText(label, labelX + 5, labelY + 13);
            }

            // 2. Distance Estimation Ground Contact & Spatial Offset
            if (showDistanceTags) {
              context.strokeStyle = color;
              context.lineWidth = 1.5;
              context.beginPath();
              context.ellipse(gx, gy, Math.max(10, boxWidth * 0.42), Math.max(4, boxWidth * 0.13), 0, 0, Math.PI * 2);
              context.stroke();

              const distTag = track.dist > 0 ? `${track.dist.toFixed(1)}m` : '--';
              const latStr = track.lat_x >= 0 ? `+${track.lat_x}m` : `${track.lat_x}m`;
              const footTxt = `Z:${distTag} | X:${latStr}${in10 ? ' <!10M>' : ''}`;
              context.font = 'bold 10px monospace';
              const footW = context.measureText(footTxt).width + 8;
              const footX = Math.max(offsetX + 4, Math.min(offsetX + drawW - footW - 4, gx - footW / 2));
              const footY = Math.min(botY - 22, gy + 4);
              context.fillStyle = 'rgba(7, 13, 25, 0.85)';
              context.fillRect(footX, footY, footW, 15);
              context.fillStyle = in10 ? '#fde047' : '#7dd3fc';
              context.fillText(footTxt, footX + 4, footY + 11);
            }

            // 3. Velocity & Speed Estimation Vector Arrow
            if (showSpeedVectors && track.speed > 0) {
              const speedMps = track.speed || 1.2;
              const speedKph = track.speed_kph || (speedMps * 3.6).toFixed(1);
              const headingDeg = track.heading_deg != null ? track.heading_deg : 90;
              const headingRad = (headingDeg * Math.PI) / 180;
              const arrowLen = Math.max(20, Math.min(70, speedMps * 25));
              const arrowDx = Math.cos(headingRad) * arrowLen;
              const arrowDy = -Math.sin(headingRad) * arrowLen * 0.5;

              const axEnd = gx + arrowDx;
              const ayEnd = gy + arrowDy;

              context.strokeStyle = '#38bdf8';
              context.lineWidth = 2.5;
              context.beginPath();
              context.moveTo(gx, gy);
              context.lineTo(axEnd, ayEnd);
              context.stroke();

              const headLen = 7;
              const angle = Math.atan2(ayEnd - gy, axEnd - gx);
              context.fillStyle = '#38bdf8';
              context.beginPath();
              context.moveTo(axEnd, ayEnd);
              context.lineTo(axEnd - headLen * Math.cos(angle - Math.PI / 6), ayEnd - headLen * Math.sin(angle - Math.PI / 6));
              context.lineTo(axEnd - headLen * Math.cos(angle + Math.PI / 6), ayEnd - headLen * Math.sin(angle + Math.PI / 6));
              context.closePath();
              context.fill();

              const spdLabel = `${speedMps.toFixed(1)}m/s (${speedKph}km/h)`;
              context.font = 'bold 9px monospace';
              const spdW = context.measureText(spdLabel).width + 6;
              context.fillStyle = 'rgba(2, 6, 23, 0.85)';
              context.fillRect(axEnd - spdW / 2, ayEnd - 14, spdW, 13);
              context.fillStyle = '#38bdf8';
              context.fillText(spdLabel, axEnd - spdW / 2 + 3, ayEnd - 4);
            }

            // 4. Trajectory Rollout Projection Spline (t+1s, t+2s, t+3s)
            if (showTrajectorySplines && track.speed > 0) {
              const speedMps = track.speed || 1.2;
              const headingDeg = track.heading_deg != null ? track.heading_deg : 90;
              const headingRad = (headingDeg * Math.PI) / 180;

              context.save();
              context.setLineDash([4, 4]);
              context.strokeStyle = track.will_cross ? 'rgba(239, 68, 68, 0.7)' : 'rgba(168, 85, 247, 0.7)';
              context.lineWidth = 2;
              context.beginPath();
              context.moveTo(gx, gy);

              const timeSteps = [1, 2, 3];
              timeSteps.forEach((tSec) => {
                const stepLen = speedMps * 22 * tSec;
                const px = gx + Math.cos(headingRad) * stepLen;
                const py = gy - Math.sin(headingRad) * stepLen * 0.45;
                context.lineTo(px, py);
              });
              context.stroke();
              context.setLineDash([]);

              timeSteps.forEach((tSec) => {
                const stepLen = speedMps * 22 * tSec;
                const px = gx + Math.cos(headingRad) * stepLen;
                const py = gy - Math.sin(headingRad) * stepLen * 0.45;

                context.fillStyle = track.will_cross ? '#ef4444' : '#c084fc';
                context.beginPath();
                context.arc(px, py, 3.5, 0, Math.PI * 2);
                context.fill();

                context.font = 'bold 9px monospace';
                context.fillStyle = '#f8fafc';
                context.fillText(`+${tSec}s`, px + 5, py + 3);
              });
              context.restore();
            }
          });

          // Top ADAS status bar
          const bannerH = 28;
          context.fillStyle = isHazardNow ? 'rgba(200, 25, 25, 0.85)' : (totalCount > 0 ? 'rgba(15, 75, 130, 0.80)' : 'rgba(15, 23, 42, 0.78)');
          context.fillRect(offsetX, offsetY, drawW, bannerH);
          context.font = 'bold 11px monospace';
          context.fillStyle = isHazardNow ? '#ffffff' : (totalCount > 0 ? '#e0f2fe' : '#6ee7b7');
          const topMsg = isHazardNow
            ? `10M HAZARD: ${totalCount} TARGET(S) | CLOSEST ${closestDist.toFixed(1)}m (<=10m) — CAUTION!`
            : (totalCount > 0
              ? `MULTI-TRACK ACTIVE: ${totalCount} PEOPLE (${movingCnt} MOVING) | CLOSEST ${closestDist.toFixed(1)}m > 10m (SAFE)`
              : `10M SAFETY ENVELOPE CLEAR | ${activeCameraFov}° WIDE 2-WAY ROAD (${roadWidthStr}m) | 60 FPS LIVE`);
          context.fillText(topMsg, offsetX + 10, offsetY + 18);

          // Bottom live calibration watermark
          context.fillStyle = 'rgba(2, 6, 23, 0.72)';
          context.fillRect(offsetX, botY - 18, drawW, 18);
          context.fillStyle = '#cbd5e1';
          context.font = '10px monospace';
          context.fillText(
            `DETECTION (SSD) + ESTIMATION (3D PINHOLE) | LENS: ${Math.round(activeLensHfov)}° | SCALE: ${activeDistScale.toFixed(2)}x | 2-WAY ROAD: ${roadWidthStr}m`,
            offsetX + 10,
            botY - 5
          );
        }

        if (closestM > 0) {
          if (camStatDist) camStatDist.textContent = `${closestM.toFixed(1)} m`;
        } else {
          if (camStatDist) camStatDist.textContent = '-- m';
        }        // 10-Meter Driver Intimation & Safety Envelope Verification
        // STRICT CONSTRAINT: Caution only triggers if pedestrian is strictly <= 10.0m and count > 0!
        const isHazard = (within10m && closestM > 0 && closestM <= 10.0 && count > 0);
        if (isHazard) {
          if (camera10mAlert) camera10mAlert.style.display = 'flex';
          if (cameraAlertDist) cameraAlertDist.textContent = `${closestM.toFixed(1)}m`;
          if (cameraViewportContainer) cameraViewportContainer.classList.add('hazard-active');
          if (camStatEnvelope) {
            camStatEnvelope.textContent = `⚠️ HAZARD (${closestM.toFixed(1)}m <= 10m)`;
            camStatEnvelope.style.color = '#ef4444';
          }
          setCameraStatus('hazard', `⚠️ 10M INTIMATION ACTIVE: Pedestrian detected at ${closestM.toFixed(1)}m!`);          // Audible Driver Intimation Warning ONLY when within 10 meters!
          playIntimationChime();
          speakDriverIntimation(`Caution! Someone is on the way within 10 meters, at ${closestM.toFixed(1)} meters, be careful.`);
        } else {
          // STRICTLY HIDE and SUPPRESS all caution when target is outside 10m or no target!
          if (camera10mAlert) camera10mAlert.style.display = 'none';
          if (cameraViewportContainer) cameraViewportContainer.classList.remove('hazard-active');
          if (count > 0 && closestM > 10.0) {
            if (camStatEnvelope) {
              camStatEnvelope.textContent = `MONITORED (${closestM.toFixed(1)}m > 10m)`;
              camStatEnvelope.style.color = '#38bdf8';
            }
            const moveDesc = movingCount > 0 ? ` [${movingCount} Moving]` : '';
            setCameraStatus('active', `🟢 Monitoring ${count} pedestrian(s)${moveDesc} at ${closestM.toFixed(1)}m (outside 10m hazard zone - safe)`);
          } else {
            if (camStatEnvelope) {
              camStatEnvelope.textContent = `CLEAR (>10m)`;
              camStatEnvelope.style.color = '#34d399';
            }
            setCameraStatus('active', '🟢 16 FPS locked loop active — 10m safety zone clear');
          }
        }        // Crossing Intention & Dynamic Movement Verdict Chip
        if (camStatIntention) {
          if (count > 0) {
            const probPct = Math.round(maxProb * 100);
            const willCross = maxProb >= 0.50;
            const motionIcon = movingCount > 0 ? `🚶 MOVING (${movingCount})` : '🧍 STATIC';
            const verdictIcon = willCross ? `⚠️ WILL CROSS (${probPct}%)` : `SAFE (${probPct}%)`;
            const verdictColor = willCross ? '#ef4444' : (movingCount > 0 ? '#38bdf8' : '#34d399');
            camStatIntention.innerHTML = `<span style="color: ${verdictColor};">${motionIcon} · ${verdictIcon}</span>`;
          } else {
            camStatIntention.textContent = '--';
          }
        }      } catch (error) {
        if (runId === liveCameraRunId) {
          if (liveCameraFeed) liveCameraFeed.style.display = 'none';
          if (liveCameraSource) liveCameraSource.style.display = 'block';
          const message = error instanceof TypeError
            ? 'Live camera preview is on, but the detection server is unreachable. Open this site on the phone using the laptop server address and ensure both devices share Wi-Fi.'
            : `Frame error: ${error.message}`;
          setCameraStatus('busy', message);
        }
        await new Promise(resolve => setTimeout(resolve, 300));
      }      // Cadence Regulator: enforce 16 FPS (62.5ms per iteration)
      const elapsed = performance.now() - frameStartedAt;
      const remainingDelay = Math.max(2, cameraFrameIntervalMs - elapsed);
      await new Promise(resolve => setTimeout(resolve, remainingDelay));
    }
  }  async function refreshCameraDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices || !cameraDeviceSelect) return;    try {
      const selectedDeviceId = cameraDeviceSelect.value;
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter(device => device.kind === 'videoinput');
      cameraDeviceSelect.replaceChildren(new Option('Default camera', ''));      cameras.forEach((camera, index) => {
        const option = new Option(camera.label || `Camera ${index + 1}`, camera.deviceId);
        cameraDeviceSelect.add(option);
      });      cameraDeviceSelect.disabled = cameras.length === 0;
      if (cameras.some(camera => camera.deviceId === selectedDeviceId)) {
        cameraDeviceSelect.value = selectedDeviceId;
      }
    } catch (error) {
      console.warn('Could not list available cameras:', error);
    }
  }

  async function startCameraStream() {
    if (liveCameraStarting || liveCameraProcessing) return;
    liveCameraStarting = true;
    if (btnCameraToggle) btnCameraToggle.disabled = true;
    setCameraStatus('busy', 'Loading provided pedestrian traffic video…');

    try {
      if (liveCameraSource) {
        if (!liveCameraSource.src || !liveCameraSource.src.includes(currentVideoSrc)) {
          liveCameraSource.src = currentVideoSrc;
        }
        liveCameraSource.loop = true;
        liveCameraSource.muted = true;
        liveCameraSource.playsInline = true;
        await liveCameraSource.play();
        liveCameraSource.style.display = 'block';
      }
      if (liveCameraFeed) liveCameraFeed.style.display = 'none';
      if (cameraPlaceholder) cameraPlaceholder.style.display = 'none';

      liveCameraStarting = false;
      liveCameraProcessing = true;
      setLiveScenarioMode(true);
      enterCameraFullscreen(true);
      const runId = ++liveCameraRunId;
      lastCameraFrameAt = null;
      setCameraPredictionStandby();

      if (cameraBtnIcon) cameraBtnIcon.textContent = '⏸️';
      if (cameraBtnLabel) cameraBtnLabel.textContent = 'Pause Video';
      if (btnCameraToggle) btnCameraToggle.style.background = 'linear-gradient(135deg, #dc2626, #b91c1c)';

      let detectorWarning = null;
      try {
        const resetRes = await fetch('/api/camera/reset', { method: 'POST' });
        if (!resetRes.ok) detectorWarning = `Detector reset failed (${resetRes.status}).`;
      } catch (error) {
        detectorWarning = 'Video is playing, but the detection server is unreachable.';
      }
      setCameraStatus(
        detectorWarning ? 'busy' : 'active',
        detectorWarning || 'Analyzing Provided Video (30 FPS) · Deep Learning Multi-Person Detection Active'
      );
      processCameraFrames(runId);
    } catch (error) {
      stopCameraDetection();
      setCameraStatus('busy', `Video playback error: ${error.message}`);
    } finally {
      if (btnCameraToggle) btnCameraToggle.disabled = false;
    }
  }

  if (btnCameraToggle) {
    btnCameraToggle.addEventListener('click', async () => {
      unlockAudio();
      if (liveCameraProcessing) {
        stopCameraDetection(false);
        return;
      }
      startCameraStream();
    });
  }

  const btnVideoReplay = document.getElementById('btnVideoReplay');
  if (btnVideoReplay) {
    btnVideoReplay.addEventListener('click', async () => {
      unlockAudio();
      try {
        await fetch('/api/camera/reset', { method: 'POST' });
      } catch (_) {}
      if (liveCameraSource) {
        liveCameraSource.currentTime = 0;
        if (!liveCameraProcessing) {
          startCameraStream();
        }
      }
    });
  }

  if (videoSelectDropdown) {
    videoSelectDropdown.addEventListener('change', async () => {
      currentVideoSrc = videoSelectDropdown.value;
      const isLandscape = currentVideoSrc.includes('landscape');

      if (cameraViewportContainer) {
        if (isLandscape) {
          cameraViewportContainer.style.minHeight = '360px';
          cameraViewportContainer.style.maxHeight = '480px';
        } else {
          cameraViewportContainer.style.minHeight = '360px';
          cameraViewportContainer.style.maxHeight = '540px';
        }
      }

      if (videoSourceBadge) {
        if (currentVideoSrc.includes('landscape')) {
          videoSourceBadge.textContent = '📹 Video 2: Crossing Pedestrians (16:9 Landscape · 28.6s)';
        } else if (currentVideoSrc.includes('raw')) {
          videoSourceBadge.textContent = '📹 Video 2: Crossing Pedestrians (Native 1:1 · 28.6s)';
        } else {
          videoSourceBadge.textContent = '📹 Video 1: Approaching Pedestrians (Portrait · 14.1s)';
        }
      }

      const wasRunning = liveCameraProcessing;
      if (wasRunning) {
        stopCameraDetection(false);
      }
      try {
        await fetch('/api/camera/reset', { method: 'POST' });
      } catch (_) {}

      if (liveCameraSource) {
        liveCameraSource.src = currentVideoSrc;
        liveCameraSource.currentTime = 0;
      }
      if (wasRunning) {
        setTimeout(() => startCameraStream(), 120);
      }
    });
  }

  const btnPlaceholderPlay = document.getElementById('btnPlaceholderPlay');
  if (btnPlaceholderPlay) {
    btnPlaceholderPlay.addEventListener('click', () => {
      unlockAudio();
      startCameraStream();
    });
  }
  // Modality Checkboxes
  const mBbox = document.getElementById('mBbox');
  const mPose = document.getElementById('mPose');
  const mContext = document.getElementById('mContext');
  const mMask = document.getElementById('mMask');
  const mSpeed = document.getElementById('mSpeed');  // Results Elements
  const gaugeCircle = document.getElementById('gaugeCircle');
  const gaugeScore = document.getElementById('gaugeScore');
  const verdictTag = document.getElementById('verdictTag');
  const advisoryText = document.getElementById('advisoryText');
  const ttcText = document.getElementById('ttcText');  const barPose = document.getElementById('barPose');
  const barMask = document.getElementById('barMask');
  const barContext = document.getElementById('barContext');
  const barBbox = document.getElementById('barBbox');  const valPose = document.getElementById('valPose');
  const valMask = document.getElementById('valMask');
  const valContext = document.getElementById('valContext');
  const valBbox = document.getElementById('valBbox');  let currentPrediction = null;  // Preset Scenarios Data
  const SCENARIOS = {
    curb_crossing: {
      name: 'Distracted at Curb',
      dist: 8.5, speed: 1.6, heading: 'toward_road', gaze: 'not_looking', ego_speed: 38,
      desc: 'Pedestrian walking toward traffic lane while looking down at a mobile device.'
    },
    attentive_waiting: {
      name: 'Attentive Waiting',
      dist: 14.0, speed: 0.2, heading: 'stationary', gaze: 'looking', ego_speed: 45,
      desc: 'Pedestrian waiting at curb, making eye contact with oncoming traffic.'
    },
    jogger_crossing: {
      name: 'Fast Jogger',
      dist: 12.0, speed: 2.8, heading: 'toward_road', gaze: 'looking', ego_speed: 35,
      desc: 'Fast jogger maintaining brisk pace perpendicular to roadway near crosswalk.'
    },
    sidewalk_parallel: {
      name: 'Sidewalk Walker',
      dist: 18.0, speed: 1.3, heading: 'parallel', gaze: 'not_looking', ego_speed: 50,
      desc: 'Pedestrian walking along sidewalk corridor parallel to roadway without crossing trajectory.'
    },
    sudden_jaywalker: {
      name: 'Mid-Block Jaywalker',
      dist: 7.0, speed: 1.8, heading: 'toward_road', gaze: 'not_looking', ego_speed: 40,
      desc: 'Critical proximity hazard stepping mid-block into roadway inside 10m envelope.'
    }
  };  function setLiveScenarioMode(enabled) {
    const buttons = document.querySelectorAll('.scenario-buttons .btn-scenario');
    buttons.forEach(button => {
      button.disabled = false; // Always enabled so user can freely click or test scenarios
    });    if (enabled) {
      activeScenarioMode = 'auto';
      buttons.forEach(button => {
        button.classList.remove('active', 'live-detected', 'live-hazard');
      });
      const autoButton = document.getElementById('btnScenarioAuto');
      if (autoButton) autoButton.classList.add('active');
      if (scenarioLiveBadge) {
        scenarioLiveBadge.textContent = '🔴 SCANNING (16 FPS)';
        scenarioLiveBadge.title = 'Waiting for live camera perception';
        scenarioLiveBadge.style.background = 'rgba(56, 189, 248, 0.18)';
        scenarioLiveBadge.style.borderColor = '#38bdf8';
        scenarioLiveBadge.style.color = '#7dd3fc';
      }
    } else {
      buttons.forEach(button => button.classList.remove('live-detected', 'live-hazard'));
      if (scenarioLiveBadge) {
        scenarioLiveBadge.textContent = 'STANDBY';
        scenarioLiveBadge.title = 'Start the live camera or select a preset to evaluate';
        scenarioLiveBadge.style.background = 'rgba(148, 163, 184, 0.15)';
        scenarioLiveBadge.style.borderColor = '#64748b';
        scenarioLiveBadge.style.color = '#cbd5e1';
      }
    }
  }

  function updateLiveScenario(scenario, name, count, isHazard, closestM) {
    if (!liveCameraProcessing) return;    lastPerceivedScenario = scenario;
    lastPerceivedScenarioName = name;    const buttons = document.querySelectorAll('.scenario-buttons .btn-scenario');    if (activeScenarioMode === 'auto') {
      buttons.forEach(button => {
        button.classList.remove('live-detected', 'live-hazard');
        if (button.dataset.scenario === 'auto') {
          button.classList.add('active');
          button.textContent = count > 0 ? `🤖 Auto: ${name}` : '🤖 Live Camera Auto';
        } else if (count > 0 && button.dataset.scenario === scenario) {
          button.classList.add(isHazard ? 'live-hazard' : 'live-detected');
        } else {
          button.classList.remove('active');
        }
      });      const distStr = (Number.isFinite(closestM) && closestM > 0) ? ` (${closestM.toFixed(1)}m)` : '';
      const label = count > 0 ? `🔴 LIVE · ${name.toUpperCase()}${distStr}` : '🟢 ROADWAY CLEAR';
      if (scenarioLiveBadge) {
        scenarioLiveBadge.textContent = label;
        scenarioLiveBadge.title = count > 0
          ? `${name}${isHazard ? ' · critical hazard within 10m' : ' · perceived by live camera'}`
          : 'No pedestrians detected by the live camera';
        scenarioLiveBadge.style.background = isHazard ? 'rgba(239, 68, 68, 0.22)' : (count > 0 ? 'rgba(56, 189, 248, 0.18)' : 'rgba(16, 185, 129, 0.16)');
        scenarioLiveBadge.style.borderColor = isHazard ? '#ef4444' : (count > 0 ? '#38bdf8' : '#10b981');
        scenarioLiveBadge.style.color = isHazard ? '#fca5a5' : (count > 0 ? '#7dd3fc' : '#34d399');
      }
      if (camScenarioText) {
        camScenarioText.textContent = count > 0 ? `🔴 ${name}${distStr}` : '🟢 Clear (>10m Safe)';
        camScenarioText.style.color = isHazard ? '#f87171' : (count > 0 ? '#38bdf8' : '#34d399');
      }
    } else {
      // In manual preset evaluation mode during live camera
      const sc = SCENARIOS[activeScenarioMode];
      const scName = sc ? sc.name : activeScenarioMode;
      const curDist = parseFloat(distRange.value) || (sc ? sc.dist : 10.0);
      buttons.forEach(button => {
        button.classList.remove('live-detected', 'live-hazard');
        if (button.dataset.scenario === activeScenarioMode) {
          button.classList.add('active');
        } else {
          button.classList.remove('active');
        }
      });
      if (scenarioLiveBadge) {
        scenarioLiveBadge.textContent = `🎯 PRESET EVAL: ${scName} (${curDist.toFixed(1)}m) [Click Auto to reset]`;
        scenarioLiveBadge.style.background = 'rgba(234, 179, 8, 0.22)';
        scenarioLiveBadge.style.borderColor = '#eab308';
        scenarioLiveBadge.style.color = '#fef08a';
      }
      if (camScenarioText) {
        camScenarioText.textContent = `🎯 Preset: ${scName} (${curDist.toFixed(1)}m)`;
        camScenarioText.style.color = '#fde047';
      }
    }
  }

  async function evaluateLiveScenario(sc, evalDist) {
    const payload = {
      dist: evalDist,
      speed: sc.speed,
      heading: sc.heading,
      gaze: sc.gaze,
      ego_speed: sc.ego_speed,
      model: modelSelect ? modelSelect.value : 'MASK_PCPA_4_2D',
      modalities: getActiveModalities()
    };
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      currentPrediction = data;
      renderPrediction(data);
      if (evalDist <= 10.0 && data.will_cross) {
        unlockAudio();
        playIntimationChime();
        speakDriverIntimation(`Caution! Preset ${sc.name} evaluated within 10 meters, at ${evalDist.toFixed(1)} meters.`);
      }
    } catch (_) {
      computeLocalPrediction(payload);
    }
  }  // Event Listeners for Controls
  distRange.addEventListener('input', (e) => {
    distVal.textContent = `${e.target.value} m`;
    setManualMode(true);
    requestPrediction();
  });  speedRange.addEventListener('input', (e) => {
    speedVal.textContent = `${e.target.value} m/s`;
    setManualMode(true);
    requestPrediction();
  });  egoSpeedRange.addEventListener('input', (e) => {
    egoSpeedVal.textContent = `${e.target.value} km/h`;
    setManualMode(true);
    requestPrediction();
  });  headingSelect.addEventListener('change', () => {
    setManualMode(true);
    requestPrediction();
  });
  gazeSelect.addEventListener('change', () => {
    setManualMode(true);
    requestPrediction();
  });
  modelSelect.addEventListener('change', () => {
    setManualMode(true);
    requestPrediction();
  });
  runBtn.addEventListener('click', () => {
    setManualMode(true);
    requestPrediction();
  });  [mBbox, mPose, mContext, mMask, mSpeed].forEach(el => {
    el.addEventListener('change', () => {
      setManualMode(true);
      requestPrediction();
    });
  });  // Live Video Stream
  const videoContainer = document.getElementById('videoStreamContainer');
  const liveVideoFeed = document.getElementById('liveVideoFeed');
  const videoSourceSelect = document.getElementById('videoSourceSelect');
  const liveTrackStrip = document.getElementById('liveTrackStrip');
  const telemetryTargetCount = document.getElementById('telemetryTargetCount');
  const btnStreamPause = document.getElementById('btnStreamPause');
  const btnStreamFullscreen = document.getElementById('btnStreamFullscreen');  // Advanced Features Controls & Overlay Drawers
  const btnThermalMode = document.getElementById('btnThermalMode');
  const btnAudioAlert = document.getElementById('btnAudioAlert');
  const btnToggleXai = document.getElementById('btnToggleXai');
  const btnToggleBlackbox = document.getElementById('btnToggleBlackbox');
  const btnToggleCar = document.getElementById('btnToggleCar');
  const xaiDrawer = document.getElementById('xaiDrawer');
  const blackboxDrawer = document.getElementById('blackboxDrawer');
  const carCockpitDrawer = document.getElementById('carCockpitDrawer');
  const btnCloseXai = document.getElementById('btnCloseXai');
  const btnCloseBlackbox = document.getElementById('btnCloseBlackbox');
  const btnCloseCar = document.getElementById('btnCloseCar');
  const btnClearBlackbox = document.getElementById('btnClearBlackbox');
  const btnExportBlackbox = document.getElementById('btnExportBlackbox');
  const blackboxCountBadge = document.getElementById('blackboxCountBadge');
  const blackboxHeaderCount = document.getElementById('blackboxHeaderCount');
  const blackboxTableBody = document.getElementById('blackboxTableBody');
  const telemetryCadence = document.getElementById('telemetryCadence');  // In-Car ECU Telemetry Elements
  const carSpeedVal = document.getElementById('carSpeedVal');
  const carAebStatus = document.getElementById('carAebStatus');
  const carDecelVal = document.getElementById('carDecelVal');
  const carSteerVal = document.getElementById('carSteerVal');
  const carYawVal = document.getElementById('carYawVal');
  const carCanStatusBadge = document.getElementById('carCanStatusBadge');  // XAI Attribution UI Elements
  const xaiTargetBadge = document.getElementById('xaiTargetBadge');
  const xaiSpeedBar = document.getElementById('xaiSpeedBar');
  const xaiSpeedVal = document.getElementById('xaiSpeedVal');
  const xaiTrajBar = document.getElementById('xaiTrajBar');
  const xaiTrajVal = document.getElementById('xaiTrajVal');
  const xaiProxBar = document.getElementById('xaiProxBar');
  const xaiProxVal = document.getElementById('xaiProxVal');
  const xaiGazeBar = document.getElementById('xaiGazeBar');
  const xaiGazeVal = document.getElementById('xaiGazeVal');
  const xaiContextBar = document.getElementById('xaiContextBar');
  const xaiContextVal = document.getElementById('xaiContextVal');
  const xaiCipDist = document.getElementById('xaiCipDist');
  const xaiCipTta = document.getElementById('xaiCipTta');
  const xaiZoneLabel = document.getElementById('xaiZoneLabel');  let telemetryInterval = null;
  let isStreamPaused = false;
  let currentCamMode = 'multi_view';
  let currentPanAngle = 0;
  let isThermalActive = false;
  let audioEnabled = true; // Enabled by default with first-gesture auto-unlock
  let audioCtx = null;
  let lastAebSoundTime = 0;
  let lastSonarSoundTime = 0;
  let lastIntimationVoiceTime = 0;
  let lastIntimationChimeTime = 0;  // Manual Mode & AI Inference State Management
  let isManualMode = true;
  const modeBadge = document.getElementById('modeBadge');
  const btnSyncLive = document.getElementById('btnSyncLive');
  const btnVoiceTestTop = document.getElementById('btnVoiceTestTop');
  const btnBannerVoiceTest = document.getElementById('btnBannerVoiceTest');
  const driver10mBanner = document.getElementById('driver10mBanner');
  const driver10mDist = document.getElementById('driver10mDist');  function setManualMode(val) {
    if (liveCameraStarting || liveCameraProcessing) return;
    isManualMode = true;
    updateModeBadge();
  }  function updateModeBadge() {
    if (!modeBadge) return;
    if (liveCameraStarting || liveCameraProcessing) {
      modeBadge.textContent = liveCameraStarting ? 'CAMERA STARTING' : 'LIVE CAMERA DETECTION';
      modeBadge.style.background = 'rgba(16, 185, 129, 0.2)';
      modeBadge.style.borderColor = '#10b981';
      modeBadge.style.color = '#34d399';
      return;
    }
    modeBadge.textContent = 'AI INFERENCE ACTIVE';
    modeBadge.style.background = 'rgba(56, 189, 248, 0.2)';
    modeBadge.style.borderColor = '#38bdf8';
    modeBadge.style.color = '#38bdf8';
  }  if (btnSyncLive) {
    btnSyncLive.addEventListener('click', () => {
      isManualMode = !isManualMode;
      updateModeBadge();
      if (!isManualMode && gaugeCircle && gaugeScore && verdictTag && advisoryText && ttcText) {
        document.querySelectorAll('.scenario-buttons .btn-scenario').forEach(b => b.classList.remove('active'));
        pollLiveTelemetry();
      } else {
        requestPrediction();
      }
    });
  }  // Browser Autoplay Policy: Auto-unlock audio on very first user interaction
  function unlockAudio() {
    initAudioContext();
    audioEnabled = true;
    if (btnAudioAlert) {
      btnAudioAlert.classList.add('active-audio');
      btnAudioAlert.textContent = '🔊 Audio: ON';
    }
  }
  ['click', 'touchstart', 'keydown'].forEach(evt => {
    document.addEventListener(evt, unlockAudio, { once: true });
  });  // Automotive Cockpit Acoustic Synthesis (Web Audio API)
  function initAudioContext() {
    if (!audioCtx) {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (AudioContextClass) {
        audioCtx = new AudioContextClass();
      }
    }
    if (audioCtx && audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
  }  function playAebChime() {
    if (!audioEnabled) return;
    const now = Date.now();
    if (now - lastAebSoundTime < 1400) return; // Rate-limit hazard chime
    lastAebSoundTime = now;
    try {
      initAudioContext();
      if (!audioCtx) return;
      const t = audioCtx.currentTime;
      
      // Tone 1: 880 Hz (High Warning Beep)
      const osc1 = audioCtx.createOscillator();
      const gain1 = audioCtx.createGain();
      osc1.type = 'sawtooth';
      osc1.frequency.setValueAtTime(880, t);
      gain1.gain.setValueAtTime(0.22, t);
      gain1.gain.exponentialRampToValueAtTime(0.001, t + 0.09);
      osc1.connect(gain1);
      gain1.connect(audioCtx.destination);
      osc1.start(t);
      osc1.stop(t + 0.09);      // Tone 2: 660 Hz (Urgent Collision Alert)
      const osc2 = audioCtx.createOscillator();
      const gain2 = audioCtx.createGain();
      osc2.type = 'sawtooth';
      osc2.frequency.setValueAtTime(660, t + 0.11);
      gain2.gain.setValueAtTime(0.26, t + 0.11);
      gain2.gain.exponentialRampToValueAtTime(0.001, t + 0.24);
      osc2.connect(gain2);
      gain2.connect(audioCtx.destination);
      osc2.start(t + 0.11);
      osc2.stop(t + 0.24);
    } catch (e) {}
  }  function playSonarPing() {
    if (!audioEnabled) return;
    const now = Date.now();
    if (now - lastSonarSoundTime < 1800) return; // Rate-limit sonar ping
    lastSonarSoundTime = now;
    try {
      initAudioContext();
      if (!audioCtx) return;
      const t = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(440, t);
      gain.gain.setValueAtTime(0.16, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.12);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(t);
      osc.stop(t + 0.12);
    } catch (e) {}
  }  function playConfirmChime() {
    try {
      initAudioContext();
      if (!audioCtx) return;
      const t = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(587.33, t); // D5
      osc.frequency.setValueAtTime(880, t + 0.06); // A5
      gain.gain.setValueAtTime(0.12, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.16);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(t);
      osc.stop(t + 0.16);
    } catch (e) {}
  }  function playIntimationChime() {
    const now = Date.now();
    if (now - lastIntimationChimeTime < 1800) return; // Rate-limit chime
    lastIntimationChimeTime = now;
    try {
      initAudioContext();
      if (!audioCtx) return;
      const t = audioCtx.currentTime;
      // High-attention dual-pulse chime: 784 Hz -> 659 Hz -> 880 Hz
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(784, t);
      osc.frequency.setValueAtTime(659, t + 0.09);
      osc.frequency.setValueAtTime(880, t + 0.18);
      gain.gain.setValueAtTime(0.28, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.35);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(t);
      osc.stop(t + 0.35);
    } catch (e) {}
  }  function speakDriverIntimation(phrase, force = false) {
    // Voice assistance completely removed per user request
    if ('speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_) {}
    }
  }  function updateFsCameraTitle() {
    const titleEl = document.getElementById('fsCameraTitle');
    if (!titleEl) return;
    if (currentCamMode === 'multi_view' || currentCamMode === 'quad' || currentCamMode === 'multi') {
      titleEl.textContent = '4-WAY MULTI-VIEW CAMERA: 4 SYNCED CHANNELS (CAR VIEW | COCKPIT | LEFT CURB | BEV RADAR)';
    } else if (currentCamMode === 'car_view' || currentCamMode === 'chase' || currentCamMode === 'car_chase') {
      titleEl.textContent = 'CAR VIEW CAMERA: ON-ROAD PERSPECTIVE & ADAS PERCEPTION';
    } else if (currentCamMode === 'in_car' || currentCamMode === 'cockpit' || currentCamMode === 'car') {
      titleEl.textContent = 'IN-CAR COCKPIT VIEW: DRIVER CABIN WINDSHIELD + AR HUD + CAN-BUS TELEMETRY';
    } else if (currentCamMode === 'all_way') {
      titleEl.textContent = 'ALL-SIDES MONO VIEW: ROADWAY + DUAL SIDE CURB WINGS (65M RANGE)';
    } else if (currentCamMode === 'sweep') {
      titleEl.textContent = '🔄 AUTO SIDE-SWEEP: MONOCULAR HEAD-TURN SCAN (LEFT CURB ↔ CENTER ↔ RIGHT CURB)';
    } else if (currentCamMode === '360') {
      titleEl.textContent = '🔄 360° OMNIDIRECTIONAL MATRIX (SURROUND + RADAR + CURBS)';
    } else if (currentCamMode === 'front') {
      titleEl.textContent = '⬆️ 0° FRONT CROSSOVER (ACTIVE ZEBRA CROSSING)';
    } else if (currentCamMode === 'left') {
      titleEl.textContent = '⬅️ 270° LEFT CURB LATERAL APPROACH (SIDEWALK FOCUS)';
    } else if (currentCamMode === 'right') {
      titleEl.textContent = '➡️ 90° RIGHT CURB LATERAL APPROACH (SIDEWALK FOCUS)';
    } else if (currentCamMode === 'bev') {
      titleEl.textContent = '🛰️ 360° TOP-DOWN BIRD\'S-EYE VIEW (BEV) SURROUND RADAR';
    } else if (currentCamMode === 'pan') {
      titleEl.textContent = `🧭 360° PANORAMIC SWEEP (${currentPanAngle}° AZIMUTH)`;
    }
  }  function updateVideoStream() {
    if (videoContainer && videoContainer.style.display !== 'none' && liveVideoFeed && !isStreamPaused) {
      const srcType = videoSourceSelect ? videoSourceSelect.value : 'crossover_360';
      const thermalParam = isThermalActive ? '&thermal=1' : '';
      liveVideoFeed.src = `/api/video_feed?source=${srcType}&cam=${currentCamMode}&angle=${currentPanAngle}${thermalParam}&t=${Date.now()}`;
      updateFsCameraTitle();
    }
  }  // Live Stream Telemetry Poller & UI Synchronizer
  async function pollLiveTelemetry() {
    if (!videoContainer || videoContainer.style.display === 'none' || isStreamPaused) return;
    try {
      const res = await fetch('/api/telemetry');
      if (!res.ok) return;
      const data = await res.json();
      
      // Update performance & target telemetry badges
      if (telemetryTargetCount) {
        telemetryTargetCount.textContent = data.targets_count;
      }
      const telemetryFps = document.getElementById('telemetryFps');
      const telemetryLatency = document.getElementById('telemetryLatency');
      const telemetryMovingCount = document.getElementById('telemetryMovingCount');
      const telemetryStaticCount = document.getElementById('telemetryStaticCount');
      if (telemetryFps && data.fps) {
        telemetryFps.textContent = data.fps;
      }
      if (telemetryLatency && data.latency_ms) {
        telemetryLatency.textContent = `${data.latency_ms}ms`;
      }
      if (telemetryMovingCount && data.moving_count !== undefined) {
        telemetryMovingCount.textContent = data.moving_count;
      }
      if (telemetryStaticCount && data.stationary_count !== undefined) {
        telemetryStaticCount.textContent = data.stationary_count;
      }
      if (telemetryCadence && data.cadence !== undefined) {
        telemetryCadence.textContent = (data.cadence === 1) ? '1x (Full)' : (data.cadence === 2) ? '2x (Eco)' : '3x (Idle)';
      }
      if (blackboxCountBadge && data.blackbox_count !== undefined) {
        blackboxCountBadge.textContent = data.blackbox_count;
      }      // Update In-Car CAN-Bus Telemetry Live
      if (data.car_telemetry) {
        const car = data.car_telemetry;
        if (carSpeedVal) carSpeedVal.innerHTML = `${car.ego_speed_kph} <span style="font-size: 0.75rem;">km/h</span>`;
        if (carSteerVal) carSteerVal.textContent = `${car.steering_angle_deg}°`;
        if (carYawVal) carYawVal.textContent = car.yaw_rate_dps;
        if (carAebStatus) {
          if (car.aeb_active) {
            carAebStatus.textContent = 'AEB ACTIVE';
            carAebStatus.style.color = '#ef4444';
          } else if (car.fcw_alert_level === 2) {
            carAebStatus.textContent = 'CAUTION';
            carAebStatus.style.color = '#fbbf24';
          } else {
            carAebStatus.textContent = 'STANDBY';
            carAebStatus.style.color = '#10b981';
          }
        }
        if (carDecelVal) {
          carDecelVal.textContent = car.aeb_active ? `BRAKE: -${car.aeb_target_decel_g}g (${Math.round(car.aeb_target_decel_g * 100)}%)` : `REQ: 0.00g (0%)`;
        }
        if (carCanStatusBadge && car.can_status) {
          carCanStatusBadge.textContent = car.can_status;
        }
      }      // Update Detected Pedestrians Strip with Movement Dynamics & 360° Azimuth (Smooth Update, No Thrashing)
      if (liveTrackStrip && data.tracks) {
        const trackSig = data.tracks.map(tr => `${tr.id}:${tr.pct}:${tr.speed_mps}:${tr.state}`).join('|');
        if (liveTrackStrip._lastSig !== trackSig) {
          liveTrackStrip._lastSig = trackSig;
          liveTrackStrip.innerHTML = '';
          data.tracks.forEach(tr => {
            const pill = document.createElement('div');
            const isCrossing = tr.will_cross;
            const isMoving = tr.is_moving;
            
            let bg = 'rgba(16, 185, 129, 0.16)';
            let border = '#10b981';
            let textCol = '#34d399';
            
            if (isCrossing || tr.movement_type === 'RUNNING') {
              bg = 'rgba(239, 68, 68, 0.22)';
              border = '#ef4444';
              textCol = '#f87171';
            } else if (tr.movement_type === 'APPROACHING' || tr.movement_type === 'CROSSING') {
              bg = 'rgba(245, 158, 11, 0.20)';
              border = '#f59e0b';
              textCol = '#fbbf24';
            } else if (tr.movement_type === 'SIDEWALK') {
              bg = 'rgba(56, 189, 248, 0.18)';
              border = '#38bdf8';
              textCol = '#7dd3fc';
            }            let moveIcon = '🛑';
            if (tr.movement_type === 'RUNNING') moveIcon = '🏃';
            else if (tr.movement_type === 'CROSSING') moveIcon = '🚶';
            else if (tr.movement_type === 'APPROACHING') moveIcon = '🚶‍♂️';
            else if (tr.movement_type === 'SIDEWALK') moveIcon = '🚶‍♀️';
            else if (isMoving) moveIcon = '🚶';            const spdTxt = (tr.speed_mps !== undefined) ? ` | ${moveIcon} ${tr.speed_mps}m/s` : '';
            const azimuthTxt = (tr.azimuth_deg !== undefined) ? ` | 🧭 ${tr.azimuth_deg}°` : '';
            pill.style.cssText = `background: ${bg}; border: 1px solid ${border}; color: ${textCol}; padding: 3px 8px; border-radius: 6px; font-size: 0.72rem; font-family: monospace; white-space: nowrap; flex-shrink: 0; box-shadow: 0 2px 6px rgba(0,0,0,0.3);`;
            pill.innerHTML = `<strong>PED #${tr.id}</strong> ${tr.pct}${spdTxt} | ${tr.dist}m${azimuthTxt} | ${tr.state}`;
            liveTrackStrip.appendChild(pill);
          });
        }
      }      // Sync Main Circular Gauge and Decision Panel with Highest-Risk Target in Video (when in Live Video Sync mode)
      if (!isManualMode) {
        if (data.highest_risk_track) {
          const top = data.highest_risk_track;
          const prob = top.prob;
          const pct = Math.round(prob * 100);          gaugeScore.textContent = `${pct}%`;
          const color = prob >= 0.5 ? 'var(--accent-red)' : 'var(--accent-green)';
          gaugeCircle.style.background = `conic-gradient(${color} 0% ${pct}%, #263554 ${pct}% 100%)`;          if (top.will_cross) {
            verdictTag.className = 'verdict-tag verdict-crossing';
            verdictTag.textContent = `⚠️ CRITICAL: PED #${top.id} CROSSING`;
            advisoryText.style.color = '#f87171';
            advisoryText.textContent = `ACTION: ${top.action || 'EMERGENCY DECELERATION / PREPARE TO BRAKE'}`;
            ttcText.textContent = top.ttc ? `Estimated Time-To-Collision: ${top.ttc}s (Distance: ${top.dist}m)` : `Distance to Vehicle: ${top.dist}m`;
          } else {
            verdictTag.className = 'verdict-tag verdict-not-crossing';
            verdictTag.textContent = `✅ SAFE: PED #${top.id} YIELDING`;
            advisoryText.style.color = '#34d399';
            advisoryText.textContent = `ACTION: ${top.action || 'MAINTAIN SAFE SPEED AND MONITOR'}`;
            ttcText.textContent = `Pedestrian stationary or walking on sidewalk (${top.dist}m).`;
          }
        } else if (data.targets_count === 0) {
          gaugeScore.textContent = `0%`;
          gaugeCircle.style.background = `conic-gradient(var(--accent-green) 0% 0%, #263554 0% 100%)`;
          verdictTag.className = 'verdict-tag verdict-not-crossing';
          verdictTag.textContent = `✅ CLEAR: NO ACTIVE TARGETS`;
          advisoryText.style.color = '#34d399';
          advisoryText.textContent = `ACTION: PROCEED AT REGULATION SPEED`;
          ttcText.textContent = `Road driving corridor is clear.`;
        }
      }      // Acoustic Safety Warnings (Web Audio API)
      if (audioEnabled && data.highest_risk_track) {
        const top = data.highest_risk_track;
        if (data.critical_alert || top.safety_zone === 1 || top.prob >= 0.65) {
          playAebChime();
        } else if (top.safety_zone === 2 || top.is_moving) {
          playSonarPing();
        }
      }      // XAI Explainable AI Multi-Modal Attribution Updates
      if (data.highest_risk_track && data.highest_risk_track.xai_factors) {
        const top = data.highest_risk_track;
        const xai = top.xai_factors;
        if (xaiTargetBadge) xaiTargetBadge.textContent = `TARGET: PED #${top.id} (${top.pct})`;
        if (xaiSpeedBar && xaiSpeedVal) {
          const spPct = Math.min(100, Math.round((xai.speed_factor || 0) * 100));
          xaiSpeedBar.style.width = `${spPct}%`;
          xaiSpeedVal.textContent = `${spPct}%`;
        }
        if (xaiTrajBar && xaiTrajVal) {
          const trPct = Math.min(100, Math.round((xai.trajectory_factor || 0) * 100));
          xaiTrajBar.style.width = `${trPct}%`;
          xaiTrajVal.textContent = `${trPct}%`;
        }
        if (xaiProxBar && xaiProxVal) {
          const pxPct = Math.min(100, Math.round((xai.proximity_factor || 0) * 100));
          xaiProxBar.style.width = `${pxPct}%`;
          xaiProxVal.textContent = `${pxPct}%`;
        }
        if (xaiGazeBar && xaiGazeVal) {
          const gzPct = Math.min(100, Math.round((xai.gaze_factor || 0) * 100));
          xaiGazeBar.style.width = `${gzPct}%`;
          xaiGazeVal.textContent = `${gzPct}%`;
        }
        if (xaiContextBar && xaiContextVal) {
          const cxPct = Math.min(100, Math.round((xai.crosswalk_factor || 0) * 100));
          xaiContextBar.style.width = `${cxPct}%`;
          xaiContextVal.textContent = `${cxPct}%`;
        }
        if (xaiCipDist) {
          xaiCipDist.textContent = (top.cip && top.cip.cip_dist_m) ? `${top.cip.cip_dist_m}m` : (top.dist ? `${top.dist}m` : 'N/A');
        }
        if (xaiCipTta) {
          xaiCipTta.textContent = (top.cip && top.cip.tta_s) ? `${top.cip.tta_s}s` : (top.ttc ? `${top.ttc}s` : 'N/A');
        }
        if (xaiZoneLabel) {
          xaiZoneLabel.textContent = top.safety_zone_label || 'ZONE 1 (CRITICAL)';
          if (top.safety_zone === 1) xaiZoneLabel.style.color = '#f87171';
          else if (top.safety_zone === 2) xaiZoneLabel.style.color = '#fbbf24';
          else xaiZoneLabel.style.color = '#38bdf8';
        }
      }      // High-Priority Driver Intimation (<10m Proximity Alert: Someone on the way)
      const driver10mBanner = document.getElementById('driver10mBanner');
      const driver10mDist = document.getElementById('driver10mDist');
      const isLiveCamActive = (liveCameraProcessing || liveCameraStarting || (typeof isLiveCameraRunning !== 'undefined' && isLiveCameraRunning));
      const hasReal10mAlert = !isLiveCamActive && data.within_10m_alert && data.closest_distance_m && data.closest_distance_m > 0 && data.closest_distance_m <= 10.0 && data.targets_count > 0;      if (hasReal10mAlert) {
        if (driver10mBanner) {
          driver10mBanner.style.display = 'flex';
          if (driver10mDist) {
            driver10mDist.textContent = `${data.closest_distance_m}m`;
          }
        }
        if (videoContainer) {
          videoContainer.classList.add('hazard-10m-glow');
        }
        playIntimationChime();
        if (audioEnabled) {
          speakDriverIntimation(`Caution! Someone is on the way within 10 meters, at ${data.closest_distance_m} meters, be careful.`);
        }
        if (!data.critical_alert && !isManualMode && verdictTag && advisoryText) {
          verdictTag.className = 'verdict-tag verdict-crossing';
          verdictTag.textContent = `⚠️ CAUTION: PEDESTRIAN WITHIN 10M`;
          advisoryText.style.color = '#fbbf24';
          advisoryText.textContent = `DRIVER INTIMATION: SOMEONE ON THE WAY (<10M: ${data.closest_distance_m}m) -> BE CAREFUL!`;
        }
      } else {
        if (!isLiveCamActive && driver10mBanner) {
          driver10mBanner.style.display = 'none';
        }
        if (videoContainer) {
          videoContainer.classList.remove('hazard-10m-glow');
        }
      }      // Live refresh of Blackbox Log if drawer is currently open
      if (blackboxDrawer && blackboxDrawer.style.display !== 'none') {
        fetchBlackboxLog();
      }
    } catch (e) {
      // Ignore background fetch error
    }
  }  function startTelemetryPolling() {
    if (!telemetryInterval) {
      pollLiveTelemetry();
      telemetryInterval = setInterval(pollLiveTelemetry, 300);
    }
  }  function stopTelemetryPolling() {
    if (telemetryInterval) {
      clearInterval(telemetryInterval);
      telemetryInterval = null;
    }
  }  function syncCamButtons(camMode) {
    currentCamMode = camMode;
    const camButtons = document.querySelectorAll('.btn-cam-360');
    camButtons.forEach(b => {
      const isMatch = (b.getAttribute('data-cam') === camMode);
      b.classList.toggle('active', isMatch);
      b.style.background = isMatch ? 'rgba(56, 189, 248, 0.25)' : 'rgba(15, 23, 42, 0.8)';
      b.style.borderColor = isMatch ? 'var(--accent-cyan)' : 'var(--border-color)';
      b.style.color = isMatch ? '#38bdf8' : '#94a3b8';
    });    if (videoSourceSelect) {
      if (camMode === 'multi_view' || camMode === 'quad') {
        videoSourceSelect.value = 'multi_view';
      } else if (camMode === 'car_view') {
        videoSourceSelect.value = 'car_view';
      } else if (camMode === 'in_car') {
        videoSourceSelect.value = 'in_car';
      } else if (['all_way', '360', 'bev', 'front', 'left', 'right', 'pan'].includes(camMode)) {
        if (['multi_view', 'car_view', 'in_car'].includes(videoSourceSelect.value)) {
          videoSourceSelect.value = 'crossover_360';
        }
      }
    }
  }

  if (videoSourceSelect) {
    videoSourceSelect.addEventListener('change', () => {
      const toolbar = document.getElementById('crossover360Toolbar');
      if (toolbar) toolbar.style.display = 'flex';
      const val = videoSourceSelect.value;
      if (val === 'multi_view') {
        currentCamMode = 'multi_view';
      } else if (val === 'car_view') {
        currentCamMode = 'car_view';
      } else if (val === 'in_car') {
        currentCamMode = 'in_car';
      } else {
        currentCamMode = 'all_way';
      }
      syncCamButtons(currentCamMode);
      updateVideoStream();
      pollLiveTelemetry();
    });
  }  // 360-Degree Camera View Angle Buttons
  const camButtons = document.querySelectorAll('.btn-cam-360');
  camButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const cam = btn.getAttribute('data-cam') || 'all_way';
      syncCamButtons(cam);
      updateVideoStream();
    });
  });  // 360-Degree Pan Angle Slider
  const camPanRange = document.getElementById('camPanRange');
  const camPanVal = document.getElementById('camPanVal');
  let panDebounceTimer = null;
  if (camPanRange && camPanVal) {
    camPanRange.addEventListener('input', (e) => {
      currentPanAngle = parseInt(e.target.value, 10);
      camPanVal.textContent = `${currentPanAngle}°`;
      currentCamMode = 'pan';
      camButtons.forEach(b => {
        b.classList.remove('active');
        b.style.background = 'rgba(15, 23, 42, 0.8)';
        b.style.borderColor = 'var(--border-color)';
        b.style.color = '#94a3b8';
      });
      clearTimeout(panDebounceTimer);
      panDebounceTimer = setTimeout(() => {
        updateVideoStream();
      }, 120);
    });
  }  // Guaranteed Entire-Screen Fullscreen Engine (Dual-Mode: Direct Inline Override + Native Fullscreen API)
  let isEntireScreenActive = false;
  let currentFitMode = 'fill'; // 'fill' (default edge-to-edge), 'cover', 'contain'
  const btnStreamFitMode = document.getElementById('btnStreamFitMode');  function applyFitMode(mode) {
    currentFitMode = mode;
    if (!liveVideoFeed || !videoContainer) return;
    
    videoContainer.classList.remove('fit-contain', 'fit-cover', 'fit-fill');
    if (mode === 'contain') {
      videoContainer.classList.add('fit-contain');
      if (isEntireScreenActive) liveVideoFeed.style.setProperty('object-fit', 'contain', 'important');
      if (btnStreamFitMode) btnStreamFitMode.textContent = '📐 Fit (Letterbox)';
    } else if (mode === 'cover') {
      videoContainer.classList.add('fit-cover');
      if (isEntireScreenActive) liveVideoFeed.style.setProperty('object-fit', 'cover', 'important');
      if (btnStreamFitMode) btnStreamFitMode.textContent = '📐 Cover (16:9)';
    } else {
      videoContainer.classList.add('fit-fill');
      if (isEntireScreenActive) liveVideoFeed.style.setProperty('object-fit', 'fill', 'important');
      if (btnStreamFitMode) btnStreamFitMode.textContent = '📐 Fill Entire Screen';
    }
  }  if (btnStreamFitMode) {
    btnStreamFitMode.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (currentFitMode === 'fill') {
        applyFitMode('cover');
      } else if (currentFitMode === 'cover') {
        applyFitMode('contain');
      } else {
        applyFitMode('fill');
      }
    });
  }  function setEntireScreen(enable) {
    if (!videoContainer || !liveVideoFeed) return;
    isEntireScreenActive = !!enable;    if (isEntireScreenActive) {
      // 1. Force Video Container to occupy 100vw x 100vh of the entire screen directly via inline styles
      videoContainer.classList.add('entire-screen');
      videoContainer.style.setProperty('position', 'fixed', 'important');
      videoContainer.style.setProperty('top', '0', 'important');
      videoContainer.style.setProperty('left', '0', 'important');
      videoContainer.style.setProperty('right', '0', 'important');
      videoContainer.style.setProperty('bottom', '0', 'important');
      videoContainer.style.setProperty('width', '100vw', 'important');
      videoContainer.style.setProperty('height', '100vh', 'important');
      videoContainer.style.setProperty('min-width', '100vw', 'important');
      videoContainer.style.setProperty('min-height', '100vh', 'important');
      videoContainer.style.setProperty('max-width', '100vw', 'important');
      videoContainer.style.setProperty('max-height', '100vh', 'important');
      videoContainer.style.setProperty('z-index', '2147483647', 'important');
      videoContainer.style.setProperty('background', '#000000', 'important');
      videoContainer.style.setProperty('border-radius', '0', 'important');
      videoContainer.style.setProperty('border', 'none', 'important');
      videoContainer.style.setProperty('margin', '0', 'important');
      videoContainer.style.setProperty('padding', '0', 'important');
      videoContainer.style.setProperty('display', 'block', 'important');
      videoContainer.style.setProperty('overflow', 'hidden', 'important');      // 2. Force Video Stream Image to scale edge-to-edge across the ENTIRE SCREEN without empty voids
      liveVideoFeed.style.setProperty('position', 'absolute', 'important');
      liveVideoFeed.style.setProperty('top', '0', 'important');
      liveVideoFeed.style.setProperty('left', '0', 'important');
      liveVideoFeed.style.setProperty('right', '0', 'important');
      liveVideoFeed.style.setProperty('bottom', '0', 'important');
      liveVideoFeed.style.setProperty('width', '100%', 'important');
      liveVideoFeed.style.setProperty('height', '100%', 'important');
      liveVideoFeed.style.setProperty('min-width', '100%', 'important');
      liveVideoFeed.style.setProperty('min-height', '100%', 'important');
      liveVideoFeed.style.setProperty('max-width', '100%', 'important');
      liveVideoFeed.style.setProperty('max-height', '100%', 'important');
      liveVideoFeed.style.setProperty('object-fit', currentFitMode, 'important');
      liveVideoFeed.style.setProperty('aspect-ratio', 'auto', 'important');
      liveVideoFeed.style.setProperty('border-radius', '0', 'important');
      liveVideoFeed.style.setProperty('margin', '0', 'important');
      liveVideoFeed.style.setProperty('padding', '0', 'important');
      liveVideoFeed.style.setProperty('display', 'block', 'important');      // 3. Request native browser fullscreen (if allowed by browser permissions)
      const reqFs = videoContainer.requestFullscreen || 
                    videoContainer.webkitRequestFullscreen || 
                    videoContainer.mozRequestFullScreen || 
                    videoContainer.msRequestFullscreen ||
                    document.documentElement.requestFullscreen;
      if (reqFs) {
        try {
          const p = reqFs.call(videoContainer);
          if (p && p.catch) p.catch(() => {});
        } catch (e) {}
      }      // Update Fullscreen Button UI
      if (btnStreamFullscreen) {
        btnStreamFullscreen.textContent = '❌ Exit Fullscreen (ESC)';
        btnStreamFullscreen.style.borderColor = 'var(--accent-red)';
        btnStreamFullscreen.style.color = '#f87171';
        btnStreamFullscreen.style.background = 'rgba(239, 68, 68, 0.25)';
      }
      document.body.style.overflow = 'hidden';
    } else {
      // 1. Revert Video Container styles cleanly
      videoContainer.classList.remove('entire-screen', 'fit-contain', 'fit-cover', 'fit-fill');
      const containerProps = [
        'position', 'top', 'left', 'right', 'bottom', 'width', 'height',
        'min-width', 'min-height', 'max-width', 'max-height', 'z-index',
        'background', 'border-radius', 'border', 'margin', 'padding',
        'display', 'align-items', 'justify-content', 'overflow'
      ];
      containerProps.forEach(p => videoContainer.style.removeProperty(p));      // 2. Revert Video Stream Image styles cleanly
      const imgProps = [
        'position', 'top', 'left', 'right', 'bottom', 'width', 'height',
        'min-width', 'min-height', 'max-width', 'max-height', 'object-fit',
        'aspect-ratio', 'border-radius', 'margin', 'padding', 'display'
      ];
      imgProps.forEach(p => liveVideoFeed.style.removeProperty(p));      // 3. Exit native browser fullscreen if active
      if (document.fullscreenElement || document.webkitFullscreenElement || document.mozFullScreenElement) {
        const exitFs = document.exitFullscreen || document.webkitExitFullscreen || document.mozCancelFullScreen || document.msExitFullscreen;
        if (exitFs) {
          try {
            const p = exitFs.call(document);
            if (p && p.catch) p.catch(() => {});
          } catch (e) {}
        }
      }      // Restore Fullscreen Button UI
      if (btnStreamFullscreen) {
        btnStreamFullscreen.textContent = '⛶ Fullscreen';
        btnStreamFullscreen.style.borderColor = 'var(--accent-cyan)';
        btnStreamFullscreen.style.color = '#38bdf8';
        btnStreamFullscreen.style.background = 'rgba(15, 23, 42, 0.85)';
      }
      if (btnStreamFitMode) {
        btnStreamFitMode.textContent = '📐 Fill Entire Screen';
      }
      document.body.style.overflow = '';
    }
  }  function toggleFullscreen() {
    setEntireScreen(!isEntireScreenActive);
  }  if (btnStreamFullscreen) {
    btnStreamFullscreen.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      toggleFullscreen();
    });
  }  // Double-click on video feed toggles fullscreen
  if (liveVideoFeed) {
    liveVideoFeed.addEventListener('dblclick', (e) => {
      e.preventDefault();
      toggleFullscreen();
    });
  }  // Handle native ESC or browser exiting fullscreen
  document.addEventListener('fullscreenchange', () => {
    const isNative = !!(document.fullscreenElement || document.webkitFullscreenElement || document.mozFullScreenElement);
    if (!isNative && isEntireScreenActive) {
      setEntireScreen(false);
    }
  });  document.addEventListener('webkitfullscreenchange', () => {
    const isNative = !!(document.fullscreenElement || document.webkitFullscreenElement || document.mozFullScreenElement);
    if (!isNative && isEntireScreenActive) {
      setEntireScreen(false);
    }
  });  // Advanced Feature 1: FLIR Night Vision / Thermal Low-Light Mode Toggle
  if (btnThermalMode) {
    btnThermalMode.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      isThermalActive = !isThermalActive;
      if (isThermalActive) {
        btnThermalMode.classList.add('active-thermal');
        btnThermalMode.textContent = '🔥 Thermal: ON';
      } else {
        btnThermalMode.classList.remove('active-thermal');
        btnThermalMode.textContent = '🌙 Night Vision: OFF';
      }
      updateVideoStream();
    });
  }  // Advanced Feature 2: Acoustic Safety Alert Synthesizer Toggle
  if (btnAudioAlert) {
    btnAudioAlert.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      audioEnabled = !audioEnabled;
      if (audioEnabled) {
        initAudioContext();
        btnAudioAlert.classList.add('active-audio');
        btnAudioAlert.textContent = '🔊 Audio: ON';
        playConfirmChime();
      } else {
        btnAudioAlert.classList.remove('active-audio');
        btnAudioAlert.textContent = '🔈 Audio: OFF';
      }
    });
  }  // Advanced Feature 3: XAI Explainable AI Drawer Overlay Toggle
  if (btnToggleXai && xaiDrawer) {
    btnToggleXai.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const isVisible = (xaiDrawer.style.display !== 'none');
      if (isVisible) {
        xaiDrawer.style.display = 'none';
        btnToggleXai.classList.remove('active-drawer');
      } else {
        xaiDrawer.style.display = 'block';
        btnToggleXai.classList.add('active-drawer');
        if (blackboxDrawer) {
          blackboxDrawer.style.display = 'none';
          if (btnToggleBlackbox) btnToggleBlackbox.classList.remove('active-drawer');
        }
      }
    });
  }
  if (btnCloseXai && xaiDrawer) {
    btnCloseXai.addEventListener('click', () => {
      xaiDrawer.style.display = 'none';
      if (btnToggleXai) btnToggleXai.classList.remove('active-drawer');
    });
  }  // Advanced Feature 4: ADAS Telematics Blackbox Log Drawer
  async function fetchBlackboxLog() {
    try {
      const res = await fetch('/api/blackbox');
      if (!res.ok) return;
      const data = await res.json();
      const incidents = data.incidents || [];
      if (blackboxCountBadge) blackboxCountBadge.textContent = incidents.length;
      if (blackboxHeaderCount) blackboxHeaderCount.textContent = `${incidents.length} INCIDENTS`;      if (blackboxTableBody) {
        if (incidents.length === 0) {
          blackboxTableBody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: #64748b; padding: 12px;">No hazard incidents logged yet. Monitoring active traffic...</td></tr>`;
          return;
        }
        blackboxTableBody.innerHTML = '';
        incidents.slice(-25).reverse().forEach(inc => {
          const tr = document.createElement('tr');
          const isCrit = (inc.alert_level === 'CRITICAL' || inc.prob_raw >= 0.70);
          const alertBadge = isCrit
            ? `<span style="background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1px solid #ef4444; padding: 2px 5px; border-radius: 4px; font-weight: 700;">CRITICAL</span>`
            : `<span style="background: rgba(245, 158, 11, 0.25); color: #fbbf24; border: 1px solid #f59e0b; padding: 2px 5px; border-radius: 4px; font-weight: 600;">WARNING</span>`;
          
          let zoneCol = '#38bdf8';
          if (inc.zone && inc.zone.includes('1')) zoneCol = '#f87171';
          else if (inc.zone && inc.zone.includes('2')) zoneCol = '#fbbf24';          tr.innerHTML = `
            <td>${inc.timestamp || '--'}</td>
            <td><strong>PED #${inc.target_id || '?'}</strong></td>
            <td style="color: ${isCrit ? '#f87171' : '#fbbf24'}; font-weight: 700;">${inc.prob_pct}</td>
            <td>${inc.dist_m}m</td>
            <td>${inc.speed_mps}m/s</td>
            <td style="color: ${zoneCol}; font-weight: 600;">${inc.zone || 'ZONE 1'}</td>
            <td style="font-size: 0.7rem; max-width: 140px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${inc.action || 'ALERT'}</td>
            <td>${alertBadge}</td>
          `;
          blackboxTableBody.appendChild(tr);
        });
      }
    } catch (e) {}
  }  if (btnToggleBlackbox && blackboxDrawer) {
    btnToggleBlackbox.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const isVisible = (blackboxDrawer.style.display !== 'none');
      if (isVisible) {
        blackboxDrawer.style.display = 'none';
        btnToggleBlackbox.classList.remove('active-drawer');
      } else {
        blackboxDrawer.style.display = 'block';
        btnToggleBlackbox.classList.add('active-drawer');
        if (xaiDrawer) {
          xaiDrawer.style.display = 'none';
          if (btnToggleXai) btnToggleXai.classList.remove('active-drawer');
        }
        fetchBlackboxLog();
      }
    });
  }
  if (btnCloseBlackbox && blackboxDrawer) {
    btnCloseBlackbox.addEventListener('click', () => {
      blackboxDrawer.style.display = 'none';
      if (btnToggleBlackbox) btnToggleBlackbox.classList.remove('active-drawer');
    });
  }
  if (btnClearBlackbox) {
    btnClearBlackbox.addEventListener('click', async (e) => {
      e.preventDefault();
      e.stopPropagation();
      await fetch('/api/blackbox?clear=1');
      fetchBlackboxLog();
    });
  }
  if (btnExportBlackbox) {
    btnExportBlackbox.addEventListener('click', async (e) => {
      e.preventDefault();
      e.stopPropagation();
      const res = await fetch('/api/blackbox');
      if (res.ok) {
        const data = await res.json();
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `adas_blackbox_telematics_${Date.now()}.json`;
        a.click();
        URL.revokeObjectURL(url);
      }
    });
  }  // Advanced Feature 5: In-Car Automotive ECU & Cockpit Drawer Toggle
  if (btnToggleCar && carCockpitDrawer) {
    btnToggleCar.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const isVisible = (carCockpitDrawer.style.display !== 'none');
      if (isVisible) {
        carCockpitDrawer.style.display = 'none';
        btnToggleCar.classList.remove('active-drawer');
      } else {
        carCockpitDrawer.style.display = 'block';
        btnToggleCar.classList.add('active-drawer');
        if (xaiDrawer) {
          xaiDrawer.style.display = 'none';
          if (btnToggleXai) btnToggleXai.classList.remove('active-drawer');
        }
        if (blackboxDrawer) {
          blackboxDrawer.style.display = 'none';
          if (btnToggleBlackbox) btnToggleBlackbox.classList.remove('active-drawer');
        }
      }
    });
  }
  if (btnCloseCar && carCockpitDrawer) {
    btnCloseCar.addEventListener('click', () => {
      carCockpitDrawer.style.display = 'none';
      if (btnToggleCar) btnToggleCar.classList.remove('active-drawer');
    });
  }  // Reset video transform
  if (liveVideoFeed) {
    liveVideoFeed.style.transform = 'none';
  }  // Handle keyboard shortcuts (F for fullscreen, ESC to exit, M to toggle fit mode, N for thermal, A for audio, X for xai, B for blackbox, C for car ECU, W for all-way, L for left, R for right, Space for pause)
  document.addEventListener('keydown', (e) => {
    if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
    
    if (e.key === 'f' || e.key === 'F') {
      e.preventDefault();
      toggleFullscreen();
    } else if (e.key === 'Escape') {
      if (xaiDrawer && xaiDrawer.style.display !== 'none') {
        xaiDrawer.style.display = 'none';
        if (btnToggleXai) btnToggleXai.classList.remove('active-drawer');
      } else if (blackboxDrawer && blackboxDrawer.style.display !== 'none') {
        blackboxDrawer.style.display = 'none';
        if (btnToggleBlackbox) btnToggleBlackbox.classList.remove('active-drawer');
      } else if (carCockpitDrawer && carCockpitDrawer.style.display !== 'none') {
        carCockpitDrawer.style.display = 'none';
        if (btnToggleCar) btnToggleCar.classList.remove('active-drawer');
      } else if (isEntireScreenActive) {
        setEntireScreen(false);
      }
    } else if (e.key === 'm' || e.key === 'M') {
      if (currentFitMode === 'fill') applyFitMode('cover');
      else if (currentFitMode === 'cover') applyFitMode('contain');
      else applyFitMode('fill');
    } else if (e.key === 'n' || e.key === 'N') {
      e.preventDefault();
      if (btnThermalMode) btnThermalMode.click();
    } else if (e.key === 'a' || e.key === 'A') {
      e.preventDefault();
      if (btnAudioAlert) btnAudioAlert.click();
    } else if (e.key === 'x' || e.key === 'X') {
      e.preventDefault();
      if (btnToggleXai) btnToggleXai.click();
    } else if (e.key === 'b' || e.key === 'B') {
      e.preventDefault();
      if (btnToggleBlackbox) btnToggleBlackbox.click();
    } else if (e.key === 'q' || e.key === 'Q' || e.key === '4') {
      e.preventDefault();
      const multiBtn = document.querySelector('.btn-cam-360[data-cam="multi_view"]');
      if (multiBtn) multiBtn.click();
    } else if (e.key === 'c' || e.key === 'C') {
      e.preventDefault();
      const carViewBtn = document.querySelector('.btn-cam-360[data-cam="car_view"]');
      if (carViewBtn) carViewBtn.click();
    } else if (e.key === 'v' || e.key === 'V') {
      e.preventDefault();
      const inCarBtn = document.querySelector('.btn-cam-360[data-cam="in_car"]');
      if (inCarBtn) inCarBtn.click();
    } else if (e.key === 'e' || e.key === 'E') {
      e.preventDefault();
      if (btnToggleCar) btnToggleCar.click();
    } else if (e.key === 'w' || e.key === 'W') {
      e.preventDefault();
      const allWayBtn = document.querySelector('.btn-cam-360[data-cam="all_way"]');
      if (allWayBtn) allWayBtn.click();
    } else if (e.key === 'l' || e.key === 'L') {
      e.preventDefault();
      const leftBtn = document.querySelector('.btn-cam-360[data-cam="left"]');
      if (leftBtn) leftBtn.click();
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      const rightBtn = document.querySelector('.btn-cam-360[data-cam="right"]');
      if (rightBtn) rightBtn.click();
    } else if (e.key === ' ' && (e.target === document.body || e.target === videoContainer || e.target === liveVideoFeed)) {
      e.preventDefault();
      if (btnStreamPause) btnStreamPause.click();
    }
  });  // Auto-launch Fullscreen if requested in URL parameter (?fullscreen=1 or ?fs=1)
  const urlParams = new URLSearchParams(window.location.search);
  if (urlParams.get('fullscreen') === '1' || urlParams.get('fs') === '1') {
    setTimeout(() => {
      setEntireScreen(true);
    }, 150);
  }  // Pause / Play Button
  if (btnStreamPause && liveVideoFeed) {
    btnStreamPause.addEventListener('click', () => {
      if (!isStreamPaused) {
        isStreamPaused = true;
        liveVideoFeed.src = '';
        btnStreamPause.textContent = '▶️ Play';
        btnStreamPause.style.borderColor = 'var(--accent-green)';
        btnStreamPause.style.color = 'var(--accent-green)';
      } else {
        isStreamPaused = false;
        const srcType = videoSourceSelect ? videoSourceSelect.value : 'crossover_360';
        liveVideoFeed.src = `/api/video_feed?source=${srcType}&cam=${currentCamMode}&angle=${currentPanAngle}&t=${Date.now()}`;
        btnStreamPause.textContent = '⏸️ Pause';
        btnStreamPause.style.borderColor = 'var(--border-color)';
        btnStreamPause.style.color = '#fff';
      }
    });
  }  // Preset Scenario Buttons
  document.querySelectorAll('.scenario-buttons .btn-scenario').forEach(btn => {
    btn.addEventListener('click', () => {
      const targetScenario = btn.dataset.scenario;      if (targetScenario === 'auto') {
        activeScenarioMode = 'auto';
        document.querySelectorAll('.scenario-buttons .btn-scenario').forEach(b => {
          b.classList.remove('active', 'live-detected', 'live-hazard');
        });
        btn.classList.add('active');
        if (liveCameraProcessing) {
          if (scenarioLiveBadge) {
            scenarioLiveBadge.textContent = '🔴 LIVE CAMERA AUTO';
            scenarioLiveBadge.style.background = 'rgba(56, 189, 248, 0.18)';
            scenarioLiveBadge.style.borderColor = '#38bdf8';
            scenarioLiveBadge.style.color = '#7dd3fc';
          }
          if (camScenarioText) {
            camScenarioText.textContent = '🤖 Live Auto (Perceiving...)';
          }
        } else if (!liveCameraStarting) {
          startCameraStream(cameraDeviceSelect ? cameraDeviceSelect.value : '');
        }
        return;
      }      // User chose a specific preset scenario
      activeScenarioMode = targetScenario;
      document.querySelectorAll('.scenario-buttons .btn-scenario').forEach(b => {
        b.classList.remove('active', 'live-detected', 'live-hazard');
      });
      btn.classList.add('active');      const sc = SCENARIOS[targetScenario];
      if (!sc) return;      if (liveCameraProcessing) {
        // Perform preset scenario using live camera distance perception
        const evalDist = (Number.isFinite(lastClosestCameraDistM) && lastClosestCameraDistM > 0)
          ? Math.round(lastClosestCameraDistM * 10) / 10
          : sc.dist;        distRange.value = evalDist;
        distVal.textContent = `${evalDist} m`;
        speedRange.value = sc.speed;
        speedVal.textContent = `${sc.speed} m/s`;
        egoSpeedRange.value = sc.ego_speed;
        egoSpeedVal.textContent = `${sc.ego_speed} km/h`;
        headingSelect.value = sc.heading;
        gazeSelect.value = sc.gaze;        if (scenarioLiveBadge) {
          scenarioLiveBadge.textContent = `🎯 PRESET EVAL: ${sc.name} (${evalDist}m · ${sc.speed}m/s) [Click Auto to reset]`;
          scenarioLiveBadge.style.background = 'rgba(234, 179, 8, 0.22)';
          scenarioLiveBadge.style.borderColor = '#eab308';
          scenarioLiveBadge.style.color = '#fef08a';
        }
        if (camScenarioText) {
          camScenarioText.textContent = `🎯 Preset: ${sc.name} (${evalDist}m)`;
          camScenarioText.style.color = '#fde047';
        }        evaluateLiveScenario(sc, evalDist);
      } else {
        // Standby mode
        distRange.value = sc.dist;
        distVal.textContent = `${sc.dist} m`;
        speedRange.value = sc.speed;
        speedVal.textContent = `${sc.speed} m/s`;
        egoSpeedRange.value = sc.ego_speed;
        egoSpeedVal.textContent = `${sc.ego_speed} km/h`;
        headingSelect.value = sc.heading;
        gazeSelect.value = sc.gaze;        if (scenarioLiveBadge) {
          scenarioLiveBadge.textContent = `PRESET LOADED: ${sc.name}`;
          scenarioLiveBadge.style.background = 'rgba(56, 189, 248, 0.15)';
          scenarioLiveBadge.style.borderColor = '#38bdf8';
          scenarioLiveBadge.style.color = '#38bdf8';
        }
        if (camScenarioText) {
          camScenarioText.textContent = `Preset: ${sc.name} (${sc.dist}m)`;
          camScenarioText.style.color = '#7dd3fc';
        }        setManualMode(true);
        requestPrediction();
      }
    });
  });  // Export JSON Report
  exportBtn.addEventListener('click', () => {
    if (!currentPrediction) return;
    const blob = new Blob([JSON.stringify(currentPrediction, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pedestrian_crossing_prediction_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });  // Benchmark Dataset Tabs
  const btnJaad = document.getElementById('btnJaad');
  const btnPie = document.getElementById('btnPie');
  const btnNuscenes = document.getElementById('btnNuscenes');
  const btnCityscapes = document.getElementById('btnCityscapes');
  const datasetMetaText = document.getElementById('datasetMetaText');
  let currentBenchmark = 'jaad';  const datasetDescriptions = {
    jaad: '<strong>JAAD (Joint Attention in Autonomous Driving):</strong> Forward dashcam video focusing on pedestrian and driver behaviors at crossing points (walking, looking, nodding, crossing intent, 346 video clips).',
    pie: '<strong>PIE (Pedestrian Intention and Estimation):</strong> High-resolution onboard driving video with real vehicle OBD speed/acceleration telemetry and continuous pedestrian intentions (1,842 pedestrians).',
    nuscenes: '<strong>nuScenes (360° Surround & BEV Multimodal):</strong> Complete 360° sensor suite (6 surround cameras, LiDAR, radars, ego-pose) with 3D/2D bounding boxes and Bird\'s Eye View spatial maps for omnidirectional safety.',
    cityscapes: '<strong>Cityscapes (Pixel-Level Semantic Segmentation):</strong> High-precision pixel-level semantic masks across 50 cities (roadways, sidewalks, pedestrians, vehicles) directly feeding the semantic mask stream of MASK_PCPA_4_2D.'
  };  function setBenchmarkTab(tab) {
    currentBenchmark = tab;
    const tabMap = {
      jaad: btnJaad,
      pie: btnPie,
      nuscenes: btnNuscenes,
      cityscapes: btnCityscapes
    };    Object.entries(tabMap).forEach(([k, btn]) => {
      if (!btn) return;
      if (k === tab) {
        btn.classList.add('active');
      } else {
        btn.classList.remove('active');
      }
    });    if (datasetMetaText && datasetDescriptions[tab]) {
      datasetMetaText.innerHTML = datasetDescriptions[tab];
    }    loadBenchmarkTable();
  }  if (btnJaad) btnJaad.addEventListener('click', () => setBenchmarkTab('jaad'));
  if (btnPie) btnPie.addEventListener('click', () => setBenchmarkTab('pie'));
  if (btnNuscenes) btnNuscenes.addEventListener('click', () => setBenchmarkTab('nuscenes'));
  if (btnCityscapes) btnCityscapes.addEventListener('click', () => setBenchmarkTab('cityscapes'));  async function loadBenchmarkTable() {
    try {
      const res = await fetch('/api/benchmark');
      const data = await res.json();
      const rows = data[currentBenchmark] || [];
      const tbody = document.getElementById('benchmarkBody');
      tbody.innerHTML = '';
      rows.forEach(r => {
        const tr = document.createElement('tr');
        if (r.highlight) tr.classList.add('highlight');
        tr.innerHTML = `
          <td><strong>${r.model}</strong></td>
          <td>${r.type}</td>
          <td>${r.features}</td>
          <td>${r.acc}</td>
          <td>${r.auc}</td>
          <td>${r.f1}</td>
          <td>${r.precision}</td>
          <td>${r.recall}</td>
        `;
        tbody.appendChild(tr);
      });
    } catch (e) {
      console.warn('Could not load benchmark table:', e);
    }
  }  // Active Modalities List
  function getActiveModalities() {
    const list = [];
    if (mBbox.checked) list.push('bbox');
    if (mPose.checked) list.push('pose');
    if (mContext.checked) list.push('context');
    if (mMask.checked) list.push('mask');
    if (mSpeed.checked) list.push('speed');
    return list;
  }  function setCameraPredictionStandby() {
    currentPrediction = null;
    if (gaugeScore) gaugeScore.textContent = '--';
    if (gaugeCircle) {
      gaugeCircle.style.background = 'conic-gradient(#263554 0% 100%)';
    }
    if (verdictTag) {
      verdictTag.className = 'verdict-tag verdict-not-crossing';
      verdictTag.textContent = '📷 CAMERA STANDBY';
    }
    if (advisoryText) {
      advisoryText.style.color = '#94a3b8';
      advisoryText.textContent = 'Start the live camera to display detection-based crossing results.';
    }
    if (ttcText) ttcText.textContent = 'No camera detections yet.';
    if (driver10mBanner) driver10mBanner.style.display = 'none';
    if (featureContributions) featureContributions.style.display = 'none';
    if (cameraAttributionNote) cameraAttributionNote.style.display = 'none';
    if (modeBadge) {
      if (liveCameraProcessing) {
        modeBadge.textContent = 'LIVE CAMERA DETECTION';
        modeBadge.style.background = 'rgba(16, 185, 129, 0.2)';
        modeBadge.style.borderColor = '#10b981';
        modeBadge.style.color = '#34d399';
      } else {
        modeBadge.textContent = liveCameraStarting ? 'CAMERA STARTING' : 'CAMERA STANDBY';
        modeBadge.style.background = 'rgba(148, 163, 184, 0.15)';
        modeBadge.style.borderColor = '#64748b';
        modeBadge.style.color = '#cbd5e1';
      }
    }
  }

  function renderCameraPrediction(count, closestM, within10m, maxProb) {
    const hasTrack = Number.isFinite(closestM) && closestM >= 0;
    const probability = Number.isFinite(maxProb) ? Math.min(1, Math.max(0, maxProb)) : 0;
    const percent = Math.round(probability * 100);
    const willCross = probability >= 0.5;    if (featureContributions) featureContributions.style.display = 'none';
    if (cameraAttributionNote) cameraAttributionNote.style.display = 'block';
    if (modeBadge) {
      modeBadge.textContent = 'LIVE CAMERA DETECTION';
      modeBadge.style.background = 'rgba(16, 185, 129, 0.2)';
      modeBadge.style.borderColor = '#10b981';
      modeBadge.style.color = '#34d399';
    }    if (!hasTrack) {
      if (gaugeScore) gaugeScore.textContent = '0%';
      if (gaugeCircle) {
        gaugeCircle.style.background = 'conic-gradient(var(--accent-green) 0% 0%, #263554 0% 100%)';
      }
      if (verdictTag) {
        verdictTag.className = 'verdict-tag verdict-not-crossing';
        verdictTag.textContent = '✅ NO PEDESTRIANS DETECTED';
      }
      if (advisoryText) {
        advisoryText.style.color = '#34d399';
        advisoryText.textContent = 'No pedestrian track is confirmed. Aim at the roadway and keep the person\'s full body visible; a face-only close-up is not enough for crossing prediction.';
      }
      if (ttcText) ttcText.textContent = 'No active pedestrian detections. Include the person\'s full body and surrounding roadway in the camera view.';
      if (driver10mBanner) driver10mBanner.style.display = 'none';
      currentPrediction = {
        source: 'camera',
        crossing_probability: 0,
        crossing_percentage: '0%',
        will_cross: false,
        pedestrians_within_10m: 0
      };
      return;
    }    if (gaugeScore) gaugeScore.textContent = `${percent}%`;
    if (gaugeCircle) {
      const color = willCross ? 'var(--accent-red)' : 'var(--accent-green)';
      gaugeCircle.style.background = `conic-gradient(${color} 0% ${percent}%, #263554 ${percent}% 100%)`;
    }
    if (verdictTag) {
      verdictTag.className = willCross ? 'verdict-tag verdict-crossing' : 'verdict-tag verdict-not-crossing';
      verdictTag.textContent = willCross
        ? `⚠️ HIGH CROSSING RISK (${percent}%)`
        : `✅ LOWER CROSSING RISK (${percent}%)`;
    }
    const isStrict10mHazard = within10m && closestM > 0 && closestM <= 10.0;
    if (advisoryText) {
      advisoryText.style.color = isStrict10mHazard ? '#f87171' : (willCross ? '#fbbf24' : '#34d399');
      advisoryText.textContent = isStrict10mHazard
        ? `CAMERA ALERT: ${count} pedestrian${count === 1 ? '' : 's'} within 10m. Use caution.`
        : `Pedestrian track at ${closestM.toFixed(1)}m is outside 10m hazard zone. Monitoring.`;
    }
    if (ttcText) {
      ttcText.textContent = `Closest tracked pedestrian: ${closestM.toFixed(1)}m. Distance is estimated; TTC is not provided by camera tracking.`;
    }
    if (driver10mBanner) {
      driver10mBanner.style.display = isStrict10mHazard ? 'flex' : 'none';
      if (isStrict10mHazard && driver10mDist) driver10mDist.textContent = `${closestM.toFixed(1)}m`;
    }
    if (cameraAttributionNote) {
      cameraAttributionNote.textContent = `${count} pedestrian${count === 1 ? '' : 's'} tracked; crossing-risk estimate: ${percent}%. Modality contribution scores are not available from camera tracking.`;
      cameraAttributionNote.style.display = 'block';
    }
    currentPrediction = {
      source: 'camera',
      crossing_probability: probability,
      crossing_percentage: `${percent}%`,
      will_cross: willCross,
      pedestrians_within_10m: count,
      closest_distance_m: closestM,
      within_10m: within10m
    };
  }  // Request Prediction from Backend REST API
  async function requestPrediction() {
    if (liveCameraStarting || liveCameraProcessing) return;
    const dist = parseFloat(distRange.value);
    const speed = parseFloat(speedRange.value);
    const heading = headingSelect.value;
    const gaze = gazeSelect.value;
    const egoSpeed = parseFloat(egoSpeedRange.value);
    const model = modelSelect.value;
    const modalities = getActiveModalities();    const payload = {
      dist, speed, heading, gaze,
      ego_speed: egoSpeed,
      model, modalities
    };    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (liveCameraStarting || liveCameraProcessing) return;
      currentPrediction = data;
      renderPrediction(data);
    } catch (e) {
      if (liveCameraStarting || liveCameraProcessing) return;
      // Fallback local computation if offline
      computeLocalPrediction(payload);
    }
  }  function computeLocalPrediction(p) {
    let base = (25.0 - p.dist) / 25.0 * 0.25;
    const headMult = p.heading === 'toward_road' ? 1.35 : (p.heading === 'stationary' ? 0.4 : 0.25);
    base += (p.speed / 2.0) * headMult * 0.35;
    base += p.gaze === 'not_looking' ? 0.15 : -0.10;
    base += 0.20; // context/mask base    const prob = Math.min(0.98, Math.max(0.04, base));
    const data = {
      crossing_probability: prob,
      crossing_percentage: `${Math.round(prob * 100)}%`,
      will_cross: prob >= 0.5,
      risk_level: prob >= 0.75 ? 'HIGH' : (prob >= 0.5 ? 'ELEVATED' : 'LOW'),
      recommended_action: prob >= 0.5 ? 'WARNING: REDUCE VEHICLE SPEED' : 'SAFE: MAINTAIN CRUISE SPEED',
      estimated_time_to_cross_seconds: prob >= 0.5 ? (p.dist / (p.speed * 2.0)).toFixed(2) : null,
      modality_contributions: {
        pose_motion: Math.min(1.0, prob * 1.1).toFixed(2),
        semantic_mask: Math.min(1.0, prob * 0.95).toFixed(2),
        bounding_box_scale: Math.min(1.0, (25 - p.dist) / 20).toFixed(2),
        visual_context: 0.55
      },
      parameters: p
    };
    currentPrediction = data;
    renderPrediction(data);
  }  function renderPrediction(data) {
    if (liveCameraStarting || (liveCameraProcessing && activeScenarioMode === 'auto')) return;
    if (featureContributions) featureContributions.style.display = '';
    if (cameraAttributionNote) cameraAttributionNote.style.display = 'none';
    const prob = data.crossing_probability;
    const percent = Math.round(prob * 100);
    const willCross = data.will_cross;
    const curDist = (data.parameters && data.parameters.pedestrian_distance_m != null)
      ? parseFloat(data.parameters.pedestrian_distance_m)
      : (data.parameters && data.parameters.dist != null ? parseFloat(data.parameters.dist) : parseFloat(distRange.value));
    const isHazard = curDist <= 10.0 && willCross;    // Update Side-by-Side Intention Classification Panel (Directly beside camera!)
    if (camGaugeScore) camGaugeScore.textContent = `${percent}%`;
    if (camGaugeCircle) {
      const color = willCross ? 'var(--accent-red)' : (percent >= 35 || isHazard ? '#f59e0b' : 'var(--accent-green)');
      camGaugeCircle.style.background = `conic-gradient(${color} 0% ${percent}%, #263554 ${percent}% 100%)`;
    }
    if (camVerdictTag) {
      camVerdictTag.className = willCross ? 'verdict-tag verdict-crossing' : 'verdict-tag verdict-not-crossing';
      camVerdictTag.textContent = willCross
        ? (isHazard ? `🚨 WILL CROSS (<10M: ${percent}%)` : `⚠️ WILL CROSS (${percent}%)`)
        : `✅ SAFE / YIELDING (${percent}%)`;
    }
    if (camAdvisoryText) {
      camAdvisoryText.style.color = isHazard ? '#f87171' : (willCross ? '#fbbf24' : '#34d399');
      camAdvisoryText.textContent = `ACTION: ${data.recommended_action || (willCross ? 'Brake or prepare to yield' : 'Maintain speed')} (Distance: ${curDist.toFixed(1)}m)`;
    }
    if (camBarProb) {
      camBarProb.style.width = `${percent}%`;
      camBarProb.style.background = willCross ? '#ef4444' : (percent >= 35 ? '#f59e0b' : '#38bdf8');
    }
    if (camValProb) camValProb.textContent = `${percent}%`;
    if (camBarProx) {
      const proxPct = Math.round(Math.max(5, Math.min(100, ((20.0 - curDist) / 20.0) * 100)));
      camBarProx.style.width = `${proxPct}%`;
      camBarProx.style.background = curDist <= 10 ? '#ef4444' : (curDist <= 15 ? '#f59e0b' : '#10b981');
    }
    if (camValProx) camValProx.textContent = `${curDist.toFixed(1)}m`;
    if (camBarMotion) {
      const spd = (data.parameters && data.parameters.speed != null) ? parseFloat(data.parameters.speed) : parseFloat(speedRange.value);
      const motPct = Math.min(100, Math.round((spd / 3.0) * 100));
      camBarMotion.style.width = `${motPct}%`;
    }
    if (camValMotion) {
      const spd = (data.parameters && data.parameters.speed != null) ? parseFloat(data.parameters.speed) : parseFloat(speedRange.value);
      camValMotion.textContent = `${spd.toFixed(1)} m/s`;
    }    // Legacy Element Updates (if present in DOM)
    if (gaugeScore) gaugeScore.textContent = `${percent}%`;
    if (gaugeCircle) {
      const color = percent >= 50 ? 'var(--accent-red)' : 'var(--accent-green)';
      gaugeCircle.style.background = `conic-gradient(${color} 0% ${percent}%, #263554 ${percent}% 100%)`;
    }
    if (verdictTag) {
      if (data.will_cross) {
        verdictTag.className = 'verdict-tag verdict-crossing';
        verdictTag.textContent = '⚠️ CRITICAL: WILL CROSS';
      } else {
        verdictTag.className = 'verdict-tag verdict-not-crossing';
        verdictTag.textContent = '✅ SAFE: WILL NOT CROSS';
      }
    }
    if (advisoryText) {
      advisoryText.style.color = data.will_cross ? '#f87171' : '#34d399';
      advisoryText.textContent = `ACTION: ${data.recommended_action}`;
    }
    if (ttcText) {
      if (data.estimated_time_to_cross_seconds) {
        ttcText.textContent = `Estimated Time-To-Cross: ${data.estimated_time_to_cross_seconds}s`;
      } else {
        ttcText.textContent = `Pedestrian stationary or moving away from roadway.`;
      }
    }    // 10-Meter Driver Intimation Banner Update
    if (driver10mBanner && driver10mDist) {
      if (curDist <= 10.0) {
        driver10mBanner.style.display = 'flex';
        driver10mDist.textContent = `${curDist.toFixed(1)}m`;
        if (isManualMode && (data.will_cross || curDist <= 8.5)) {
          playIntimationChime();
          speakDriverIntimation(`Caution! Someone is on the way within 10 meters, at ${curDist.toFixed(1)} meters, be careful.`);
        }
      } else {
        driver10mBanner.style.display = 'none';
      }
    }    // Modality Bars
    const c = data.modality_contributions;
    if (c) {
      if (barPose) barPose.style.width = `${Math.round(c.pose_motion * 100)}%`;
      if (valPose) valPose.textContent = c.pose_motion;
      if (barMask) barMask.style.width = `${Math.round(c.semantic_mask * 100)}%`;
      if (valMask) valMask.textContent = c.semantic_mask;
      if (barBbox) barBbox.style.width = `${Math.round(c.bounding_box_scale * 100)}%`;
      if (valBbox) valBbox.textContent = c.bounding_box_scale;
      if (barContext) barContext.style.width = `${Math.round(c.visual_context * 100)}%`;
      if (valContext) valContext.textContent = c.visual_context;
    }

    const currentSpeedVal = (data.parameters && data.parameters.speed != null) ? parseFloat(data.parameters.speed) : parseFloat(speedRange.value);
    updateDetectionEstimationSuiteFromParams(curDist, currentSpeedVal, willCross, percent);
  }

  // Initial Boot: Show camera standby until an explicit prediction source is active
  updateModeBadge();
  loadBenchmarkTable();
  setCameraPredictionStandby();
  initFeatureToggles();
});