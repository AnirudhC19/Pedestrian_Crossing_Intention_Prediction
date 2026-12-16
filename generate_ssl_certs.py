"""
Self-Signed SSL/TLS Certificate Generator
Generates cert.pem and key.pem for secure HTTPS deployment.
Enables camera access (WebRTC getUserMedia) from mobile devices across LAN.
"""

import os
import sys
import datetime
import socket
import ipaddress

def generate_self_signed_cert(cert_path="cert.pem", key_path="key.pem", days=365):
    try:
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.primitives import serialization
    except ImportError:
        print("[-] The 'cryptography' package is required to generate SSL certificates.")
        print("    Install it via: pip install cryptography")
        return False

    print(f"[*] Generating 2048-bit RSA private key...")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "ADAS Safety AI"),
        x509.NameAttribute(NameOID.COMMON_NAME, "Pedestrian Prediction Server"),
    ])

    san_list = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]

    # Add LAN IPs
    try:
        hostname = socket.gethostname()
        for item in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip_str = item[4][0]
            if not ip_str.startswith("127."):
                san_list.append(x509.IPAddress(ipaddress.IPv4Address(ip_str)))
    except Exception:
        pass

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=days))
        .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
        .sign(key, hashes.SHA256())
    )

    with open(key_path, "wb") as f:
        f.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    print(f"[+] Successfully generated SSL certificate:")
    print(f"    - Certificate: {os.path.abspath(cert_path)}")
    print(f"    - Private Key: {os.path.abspath(key_path)}")
    print(f"    - Valid for:   {days} days")
    return True

if __name__ == "__main__":
    generate_self_signed_cert()
