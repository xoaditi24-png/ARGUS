"""
ARGUS - Feature Extraction
============================
Converts raw quad-modal time-series windows into a unified feature vector,
following the Stage-1 pipeline from the project proposal:

    - Acoustic    -> band-energy spectrum (mel-spectrogram approximation)
    - Vibration   -> FFT peak frequency + band energies (bearing defect bands)
    - Thermal     -> rolling mean, std, and trend (slope)
    - Current     -> RMS, peak, and harmonic energy

All features are concatenated into a single fixed-length vector per window,
which is the input to the per-sensor autoencoders, KMeans state detector,
and the temporal fusion model.
"""

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.stats import linregress

from .simulator import SAMPLE_RATE, WINDOW_SAMPLES

N_MEL_BANDS = 8
N_VIB_BANDS = 8


def _band_energies(signal, sample_rate, n_bands, fmax=None):
    """Split the FFT magnitude spectrum into n_bands log-spaced bands and
    return the energy in each band -- a lightweight stand-in for a
    mel-spectrogram / vibration band-energy feature set."""
    spectrum = np.abs(rfft(signal))
    freqs = rfftfreq(len(signal), d=1.0 / sample_rate)

    fmax = fmax or sample_rate / 2
    # log-spaced band edges from 1 Hz to fmax
    edges = np.logspace(0, np.log10(fmax), n_bands + 1)

    energies = np.zeros(n_bands)
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if mask.any():
            energies[i] = np.sum(spectrum[mask] ** 2)
    return energies


def _dominant_frequency(signal, sample_rate):
    spectrum = np.abs(rfft(signal))
    freqs = rfftfreq(len(signal), d=1.0 / sample_rate)
    spectrum[0] = 0  # ignore DC component
    return freqs[np.argmax(spectrum)]


def extract_acoustic_features(acoustic):
    bands = _band_energies(acoustic, SAMPLE_RATE, N_MEL_BANDS, fmax=400)
    rms = np.sqrt(np.mean(acoustic ** 2))
    return np.concatenate([bands, [rms]])  # length N_MEL_BANDS + 1


def extract_vibration_features(vibration):
    bands = _band_energies(vibration, SAMPLE_RATE, N_VIB_BANDS, fmax=300)
    rms = np.sqrt(np.mean(vibration ** 2))
    dom_freq = _dominant_frequency(vibration, SAMPLE_RATE)
    return np.concatenate([bands, [rms, dom_freq]])  # length N_VIB_BANDS + 2


def extract_thermal_features(thermal):
    mean = np.mean(thermal)
    std = np.std(thermal)
    t = np.arange(len(thermal))
    slope = linregress(t, thermal).slope
    return np.array([mean, std, slope])  # length 3


def extract_current_features(current):
    rms = np.sqrt(np.mean(current ** 2))
    peak = np.max(np.abs(current))
    # 2nd-harmonic energy as a proxy for winding-fault harmonic distortion
    spectrum = np.abs(rfft(current))
    freqs = rfftfreq(len(current), d=1.0 / SAMPLE_RATE)
    harmonic_band = spectrum[(freqs >= 90) & (freqs <= 110)]
    harmonic_energy = np.sum(harmonic_band ** 2)
    return np.array([rms, peak, harmonic_energy])  # length 3


# Named slices into the fused feature vector -- used by autoencoders
# (per-sensor) and by the explainability module to map feature indices
# back to a sensor modality + human-readable name.
FEATURE_SCHEMA = {
    "acoustic": {
        "size": N_MEL_BANDS + 1,
        "names": [f"acoustic_band_{i}" for i in range(N_MEL_BANDS)] + ["acoustic_rms"],
    },
    "vibration": {
        "size": N_VIB_BANDS + 2,
        "names": [f"vibration_band_{i}" for i in range(N_VIB_BANDS)] + ["vibration_rms", "vibration_dom_freq"],
    },
    "thermal": {
        "size": 3,
        "names": ["thermal_mean", "thermal_std", "thermal_slope"],
    },
    "current": {
        "size": 3,
        "names": ["current_rms", "current_peak", "current_harmonic_energy"],
    },
}

FEATURE_NAMES = (
    FEATURE_SCHEMA["acoustic"]["names"]
    + FEATURE_SCHEMA["vibration"]["names"]
    + FEATURE_SCHEMA["thermal"]["names"]
    + FEATURE_SCHEMA["current"]["names"]
)


def get_sensor_slice(modality):
    """Return the (start, end) index range of a modality within the fused vector."""
    order = ["acoustic", "vibration", "thermal", "current"]
    start = 0
    for m in order:
        size = FEATURE_SCHEMA[m]["size"]
        if m == modality:
            return start, start + size
        start += size
    raise ValueError(f"Unknown modality: {modality}")


def extract_features(window):
    """Extract and concatenate features for all four modalities from a
    raw window dict (as produced by simulator.generate_window)."""
    acoustic_f = extract_acoustic_features(window["acoustic"])
    vibration_f = extract_vibration_features(window["vibration"])
    thermal_f = extract_thermal_features(window["thermal"])
    current_f = extract_current_features(window["current"])
    return np.concatenate([acoustic_f, vibration_f, thermal_f, current_f])


def extract_dataset_features(dataset):
    """Vectorized feature extraction over a list of window dicts.

    Returns:
        X: (n_samples, n_features) array
        y: (n_samples,) array of labels (0=normal, 1=fault)
        states: list of operational state strings
        fault_types: list of fault type strings
    """
    X = np.stack([extract_features(w) for w in dataset])
    y = np.array([w["label"] for w in dataset])
    states = [w["state"] for w in dataset]
    fault_types = [w["fault_type"] for w in dataset]
    return X, y, states, fault_types


if __name__ == "__main__":
    from .simulator import generate_dataset

    ds = generate_dataset(n_normal=5, n_fault_per_type=1)
    X, y, states, fault_types = extract_dataset_features(ds)
    print("Feature matrix shape:", X.shape)
    print("Number of feature names:", len(FEATURE_NAMES))
    assert X.shape[1] == len(FEATURE_NAMES)
    print("Labels:", y)
