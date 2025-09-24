import pandas as pd
import numpy as np
import joblib
from rf_extractor import extract_features, SEGMENT_SIZE

MODEL_FILE = "rf_model.pkl"

# Load model
data = joblib.load(MODEL_FILE)
model = data["model"]
classes = data["classes"]

# Load CSV
df = pd.read_csv("test/data.csv")
labels = df["label"].values if "label" in df.columns else None

preds_full = np.empty(len(df), dtype=object)  # store predictions aligned with rows

# Process each sensor separately
for sensor_id, sensor_df in df.groupby("id"):
    gas = sensor_df["gas_resistance"].values
    hum = sensor_df["humidity"].values if "humidity" in sensor_df.columns else None
    temp = sensor_df["temperature"].values if "temperature" in sensor_df.columns else None
    indices = sensor_df.index.values  # original row indices to align predictions
    
    sensor_preds = []
    for start in range(len(sensor_df) - SEGMENT_SIZE + 1):
        end = start + SEGMENT_SIZE
        feat = extract_features(
            gas[start:end],
            hum[start:end] if hum is not None else None,
            temp[start:end] if temp is not None else None,
            sensor_id=sensor_id
        )
        pred_label = model.predict(feat)[0]
        sensor_preds.append(pred_label)
    
    # Pad first SEGMENT_SIZE-1 rows to align with original sensor_df
    sensor_preds = [sensor_preds[0]]*(SEGMENT_SIZE-1) + sensor_preds
    
    # Assign predictions to the correct rows in the full array
    for idx, p in zip(indices, sensor_preds):
        preds_full[idx] = classes[p]

print(preds_full)

# Evaluate
print("\nSample predictions:")
for i in range(len(preds_full)):
    true_label = labels[i] if labels is not None else 'N/A'
    print(f"Row {i}: Predicted={preds_full[i]}, True={true_label}")

if labels is not None:
    from sklearn.metrics import classification_report, accuracy_score
    print("\nClassification Report:\n")
    print(classification_report(labels, preds_full))
    print(f"Final Accuracy: {accuracy_score(labels, preds_full)*100:.2f}%")
