"""
ARGUS - Quad-Modal Sensor Data Simulator
==========================================
Since real sensor hardware (USB mic, MPU6050, MLX90614, ACS712) is not yet
wired up, this module generates physically-plausible synthetic signals for
all four modalities -- acoustic, vibration, thermal, and electrical current --
across three operational states (startup, full_load, idle) and three
induced fault types (bearing_wear, winding_fault, overheating).

Replace this module with real sensor drivers once the hardware rig
(Raspberry Pi 4 + sensors) described in the project proposal is assembled --
every downstream module (features, autoencoder, fusion, consensus) consumes
the same window dict format, so the rest of the pipeline does not change.
"""

import numpy as np

SAMPLE_RATE = 1000          # Hz, shared sampling rate for all 4 channels
WINDOW_SECONDS = 1.0        # length of one analysis window
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)

OPERATIONAL_STATES = ["startup", "full_load", "idle"]
FAULT_TYPES = ["none", "bearing_wear", "winding_fault", "overheating"]

# Baseline operating parameters per state: (rpm, load_fraction, base_temp_C)
STATE_PARAMS = {
    "startup":   {"rpm": 800,  "load": 0.3, "temp": 35.0},
    "full_load": {"rpm": 1500, "load": 0.9, "temp": 55.0},
    "idle":      {"rpm": 400,  "load": 0.1, "temp": 30.0},
}


def _base_signals(state, rng):
    """Generate one window of normal quad-modal data for a given state."""
    p = STATE_PARAMS[state]
    t = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE

    rpm_hz = p["rpm"] / 60.0  # fundamental rotation frequency

    # Acoustic: broadband motor hum + rotation harmonic + noise
    acoustic = (
        0.3 * np.sin(2 * np.pi * rpm_hz * t)
        + 0.15 * np.sin(2 * np.pi * 2 * rpm_hz * t)
        + 0.05 * rng.normal(0, 1, WINDOW_SAMPLES)
    )

    # Vibration: dominant at rotation frequency, amplitude scales with load
    vibration = (
        (0.2 + 0.3 * p["load"]) * np.sin(2 * np.pi * rpm_hz * t)
        + 0.03 * rng.normal(0, 1, WINDOW_SAMPLES)
    )

    # Thermal: slow-varying, near base temperature with small drift/noise
    thermal = p["temp"] + 0.5 * np.sin(2 * np.pi * 0.05 * t) + 0.1 * rng.normal(0, 1, WINDOW_SAMPLES)

    # Current: proportional to load, with ripple at rotation harmonic
    base_current = 1.0 + 4.0 * p["load"]
    current = (
        base_current
        + 0.1 * np.sin(2 * np.pi * 2 * rpm_hz * t)
        + 0.05 * rng.normal(0, 1, WINDOW_SAMPLES)
    )

    return acoustic, vibration, thermal, current, rpm_hz


def _inject_fault(acoustic, vibration, thermal, current, fault_type, rng, t):
    """Modify base signals to reflect a specific fault signature."""
    if fault_type == "bearing_wear":
        # High-frequency vibration/acoustic spike (bearing defect frequency ~200 Hz)
        spike = 0.6 * np.sin(2 * np.pi * 200 * t) * np.exp(-((t - 0.5) ** 2) / 0.05)
        vibration = vibration + spike
        acoustic = acoustic + 0.4 * spike

    elif fault_type == "winding_fault":
        # Electrical current spike + slight harmonic distortion
        current = current + 0.8 + 0.3 * np.sin(2 * np.pi * 100 * t)
        acoustic = acoustic + 0.1 * rng.normal(0, 1, len(t))

    elif fault_type == "overheating":
        # Gradual thermal rise + mild vibration increase from thermal expansion
        thermal = thermal + np.linspace(0, 12, len(t))
        vibration = vibration * 1.3

    return acoustic, vibration, thermal, current


def generate_window(state=None, fault_type="none", rng=None):
    """
    Generate a single labeled window of quad-modal sensor data.

    Returns a dict:
        {
          "acoustic": np.ndarray, "vibration": np.ndarray,
          "thermal": np.ndarray, "current": np.ndarray,
          "state": str, "fault_type": str, "label": int (0=normal, 1=fault),
          "rpm_hz": float
        }
    """
    rng = rng or np.random.default_rng()
    state = state or rng.choice(OPERATIONAL_STATES)
    t = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE

    acoustic, vibration, thermal, current, rpm_hz = _base_signals(state, rng)

    if fault_type != "none":
        acoustic, vibration, thermal, current = _inject_fault(
            acoustic, vibration, thermal, current, fault_type, rng, t
        )

    return {
        "acoustic": acoustic,
        "vibration": vibration,
        "thermal": thermal,
        "current": current,
        "state": state,
        "fault_type": fault_type,
        "label": 0 if fault_type == "none" else 1,
        "rpm_hz": rpm_hz,
    }


def generate_dataset(n_normal=300, n_fault_per_type=60, seed=42):
    """
    Generate a labeled dataset of windows covering all operational states,
    with both normal and faulty examples.

    Returns a list of window dicts.
    """
    rng = np.random.default_rng(seed)
    dataset = []

    for _ in range(n_normal):
        state = rng.choice(OPERATIONAL_STATES)
        dataset.append(generate_window(state=state, fault_type="none", rng=rng))

    for fault_type in FAULT_TYPES[1:]:
        for _ in range(n_fault_per_type):
            state = rng.choice(OPERATIONAL_STATES)
            dataset.append(generate_window(state=state, fault_type=fault_type, rng=rng))

    rng.shuffle(dataset)
    return dataset


if __name__ == "__main__":
    ds = generate_dataset(n_normal=5, n_fault_per_type=1)
    print(f"Generated {len(ds)} windows")
    print("Sample window keys:", list(ds[0].keys()))
    print("Sample state/fault/label:", ds[0]["state"], ds[0]["fault_type"], ds[0]["label"])
