"""
ARGUS - Encrypted Black Box Fault Logger (Stage 6 / Layer 6)
===============================================================
On every confirmed fault, stores an encrypted, integrity-protected snapshot
of the 10-second sensor window leading up to the event, along with the
consensus decision, explanation, and recommendation -- providing
forensic-grade evidence for post-incident analysis, as described in the
proposal's "flight-recorder-level security" requirement.

Uses Fernet (AES-128-CBC + HMAC-SHA256) from the `cryptography` library,
which provides both confidentiality and tamper-detection (any modification
to the encrypted blob causes decryption to fail).

In production, the Fernet key should be generated once and stored securely
(e.g., on a hardware security module or a file with restrictive
permissions) -- NOT regenerated on every run as this demo does for
simplicity.
"""

import json
import os
import time
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class BlackBoxLogger:
    def __init__(self, log_dir="logs", key_path="logs/blackbox.key"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.key_path = Path(key_path)

        if self.key_path.exists():
            self.key = self.key_path.read_bytes()
        else:
            self.key = Fernet.generate_key()
            self.key_path.write_bytes(self.key)

        self.fernet = Fernet(self.key)

    def log_event(self, sensor_window, consensus_info, explanation, recommendation):
        """
        Encrypt and store a fault event snapshot.

        Args:
            sensor_window: dict of raw sensor arrays (acoustic, vibration,
                            thermal, current) -- will be converted to lists
                            for JSON serialization.
            consensus_info: dict, e.g. {"fusion_flag": True, "agreeing_sensors": [...]}
            explanation: list of (feature_name, contribution) tuples
            recommendation: dict from recommendation.recommend(...)

        Returns:
            path to the encrypted log file written.
        """
        record = {
            "timestamp": time.time(),
            "sensor_window": {k: list(v) for k, v in sensor_window.items() if hasattr(v, "__iter__")},
            "consensus": consensus_info,
            "explanation": explanation,
            "recommendation": recommendation,
        }

        payload = json.dumps(record).encode("utf-8")
        encrypted = self.fernet.encrypt(payload)

        filename = self.log_dir / f"fault_{int(record['timestamp'] * 1000)}.enc"
        filename.write_bytes(encrypted)
        return filename

    def read_event(self, filepath):
        """Decrypt and return a fault event record. Raises InvalidToken if
        the file has been tampered with or the key does not match."""
        encrypted = Path(filepath).read_bytes()
        try:
            payload = self.fernet.decrypt(encrypted)
        except InvalidToken as e:
            raise ValueError("Black box log integrity check failed -- file may be tampered or corrupted.") from e
        return json.loads(payload.decode("utf-8"))

    def list_events(self):
        return sorted(self.log_dir.glob("fault_*.enc"))


if __name__ == "__main__":
    import numpy as np

    logger = BlackBoxLogger(log_dir="logs_demo", key_path="logs_demo/blackbox.key")

    sensor_window = {
        "acoustic": np.random.randn(100),
        "vibration": np.random.randn(100),
        "thermal": np.random.randn(100) + 60,
        "current": np.random.randn(100) + 5,
    }
    consensus_info = {"fusion_flag": True, "agreeing_sensors": ["vibration", "acoustic"]}
    explanation = [("vibration_band_7", 0.7), ("acoustic_band_7", 0.2), ("acoustic_rms", 0.1)]
    recommendation = {"action": "Inspect bearings.", "urgency": "high", "based_on": "vibration_band_7"}

    path = logger.log_event(sensor_window, consensus_info, explanation, recommendation)
    print(f"Logged encrypted fault event to: {path}")

    record = logger.read_event(path)
    print("Decrypted record keys:", list(record.keys()))
    print("Recommendation:", record["recommendation"])

    # cleanup demo artifacts
    for f in logger.list_events():
        os.remove(f)
    os.remove(logger.key_path)
    os.rmdir(logger.log_dir)
