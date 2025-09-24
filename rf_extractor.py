import numpy as np

SEGMENT_SIZE = 20
OVERLAP = 10

def safe_normalize(x):
    x = np.array(x, dtype=float)
    mean = np.mean(x)
    std = np.std(x)
    if std == 0 or np.isnan(std):
        return np.zeros_like(x)
    return (x - mean) / (std + 1e-8)

def extract_features(gas, humidity=None, temperature=None, sensor_id=None):
    gas = np.array(gas, dtype=float)
    humidity = np.array(humidity, dtype=float) if humidity is not None else np.zeros_like(gas)
    temperature = np.array(temperature, dtype=float) if temperature is not None else np.zeros_like(gas)
    
    features = []

    # Basic stats — normalize mean/std/min/max for each sensor
    for arr in [gas, humidity, temperature]:
        stats = [np.mean(arr), np.std(arr), np.min(arr), np.max(arr)]
        stats[:2] = safe_normalize(stats[:2])  # normalize only mean and std
        features.extend(stats)

    # Baseline-independent gas features
    gas_mean = np.mean(gas)
    rel_gas = gas - gas_mean
    rel_stats = [np.mean(rel_gas), np.std(rel_gas), np.min(rel_gas), np.max(rel_gas)]
    rel_stats[:2] = safe_normalize(rel_stats[:2])
    features.extend(rel_stats)

    # Temporal derivative features — slopes
    diffs = np.diff(gas)
    temporal = [
        np.mean(diffs),
        np.min(diffs),
        np.max(diffs),
        np.std(diffs)
    ]
    temporal = safe_normalize(temporal)  # normalize only continuous slopes
    features.extend(temporal)

    # Count features — DO NOT normalize counts
    features.append(np.sum(diffs < 0))     # number of drops
    features.append(np.sum(diffs > 0))     # number of rises

    # Drop magnitude / duration — DO NOT normalize
    drops = diffs[diffs < 0]
    features.append(np.sum(drops))                  # total drop
    features.append(len(drops))                     # duration of drops
    features.append(np.mean(drops) if len(drops) > 0 else 0)  # avg drop magnitude

    # Append sensor index
    if sensor_id is not None:
        features.append(sensor_id)

    return np.array(features).reshape(1, -1)


def extract_features_peak(gas, humidity=None, temperature=None, sensor_id=None):
    gas = np.array(gas, dtype=float)
    humidity = np.array(humidity, dtype=float) if humidity is not None else np.zeros_like(gas)
    temperature = np.array(temperature, dtype=float) if temperature is not None else np.zeros_like(gas)
    
    features = []

    # ---------------- Basic stats ----------------
    for arr in [gas, humidity, temperature]:
        stats = [np.mean(arr), np.std(arr), np.min(arr), np.max(arr)]
        stats[:2] = safe_normalize(stats[:2])  # normalize mean and std
        features.extend(stats)

    # ---------------- Baseline-independent gas ----------------
    gas_mean = np.mean(gas)
    rel_gas = gas - gas_mean
    rel_stats = [np.mean(rel_gas), np.std(rel_gas), np.min(rel_gas), np.max(rel_gas)]
    rel_stats[:2] = safe_normalize(rel_stats[:2])
    features.extend(rel_stats)

    # ---------------- Temporal derivative features ----------------
    diffs = np.diff(gas)
    temporal = [np.mean(diffs), np.min(diffs), np.max(diffs), np.std(diffs)]
    temporal = safe_normalize(temporal)
    features.extend(temporal)

    # ---------------- Second derivative (acceleration) ----------------
    ddiffs = np.diff(diffs)
    acc_features = [np.mean(ddiffs), np.min(ddiffs), np.max(ddiffs), np.std(ddiffs)]
    acc_features = safe_normalize(acc_features)
    features.extend(acc_features)

    # ---------------- Count features ----------------
    features.append(np.sum(diffs < 0))     # number of drops
    features.append(np.sum(diffs > 0))     # number of rises

    # ---------------- Drop magnitude / duration ----------------
    drops = diffs[diffs < 0]
    features.append(np.sum(drops))                  # total drop
    features.append(len(drops))                     # duration of drops
    features.append(np.mean(drops) if len(drops) > 0 else 0)  # avg drop magnitude

    # ---------------- Peak/shape features ----------------
    peak_threshold = 0.5 * np.std(gas)  # threshold for detecting peaks
    peaks = gas[1:-1][(gas[1:-1] > gas[:-2]) & (gas[1:-1] > gas[2:]) & (gas[1:-1] > peak_threshold)]
    features.append(len(peaks))                       # number of peaks
    features.append(np.mean(peaks) if len(peaks) > 0 else 0)  # average peak height
    features.append(np.max(peaks) if len(peaks) > 0 else 0)   # max peak height

    # ---------------- Sensor ID ----------------
    if sensor_id is not None:
        features.append(sensor_id)

    return np.array(features).reshape(1, -1)
