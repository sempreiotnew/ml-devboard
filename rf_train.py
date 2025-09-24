# import pandas as pd
# import numpy as np
# import glob
# import joblib
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.utils import resample
# from rf_extractor import extract_features, SEGMENT_SIZE, OVERLAP

# MODEL_FILE = "rf_model.pkl"

# # Load CSV files
# csv_files = glob.glob("./test/*.csv")
# if not csv_files:
#     raise ValueError("No CSV files found in ./test")
# else:
#     print("Files:")
#     for file in csv_files: print(file)
    
# X_all, y_all = [], []
# labels_list = []

# for file in csv_files:
#     df = pd.read_csv(file)
#     gas = df["gas_resistance"].values
#     hum = df["humidity"].values if "humidity" in df.columns else None
#     temp = df["temperature"].values if "temperature" in df.columns else None
#     labels = df["label"].values

#     step = SEGMENT_SIZE - OVERLAP
#     for start in range(0, len(df)-SEGMENT_SIZE+1, step):
#         end = start + SEGMENT_SIZE
#         segment_gas = gas[start:end]
#         segment_hum = hum[start:end] if hum is not None else None
#         segment_temp = temp[start:end] if temp is not None else None
#         feat = extract_features(segment_gas, segment_hum, segment_temp)
#         X_all.append(feat[0])
#         y_all.append(labels[end-1])

# X_all = np.array(X_all)
# y_all = np.array(y_all)

# # Balance classes
# unique, counts = np.unique(y_all, return_counts=True)
# if len(unique) == 2:
#     min_class = unique[np.argmin(counts)]
#     max_class = unique[np.argmax(counts)]
#     min_idx = np.where(y_all == min_class)[0]
#     max_idx = np.where(y_all == max_class)[0]
#     upsample_idx = resample(min_idx, replace=True, n_samples=len(max_idx), random_state=42)
#     X_all = np.concatenate([X_all[max_idx], X_all[upsample_idx]], axis=0)
#     y_all = np.concatenate([y_all[max_idx], y_all[upsample_idx]], axis=0)

# # Encode labels
# le = LabelEncoder()
# y_all_enc = le.fit_transform(y_all)

# # Train/test split
# X_train, X_val, y_train, y_val = train_test_split(X_all, y_all_enc, test_size=0.2, stratify=y_all_enc, random_state=42)

# # Train RandomForest
# clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
# clf.fit(X_train, y_train)

# # Validation
# y_pred = clf.predict(X_val)
# from sklearn.metrics import classification_report, accuracy_score
# print("📊 Validation Report:")
# print(classification_report(y_val, y_pred, target_names=le.classes_))
# print(f"Accuracy: {accuracy_score(y_val, y_pred)*100:.2f}%")

# # Save model
# joblib.dump({"model": clf, "classes": le.classes_}, MODEL_FILE)
# print(f"✅ Model saved to {MODEL_FILE}")



import pandas as pd
import numpy as np
import glob
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from rf_extractor import extract_features, SEGMENT_SIZE, OVERLAP

MODEL_FILE = "rf_model.pkl"

# Load CSV files
csv_files = glob.glob("./test/*.csv")
if not csv_files:
    raise ValueError("No CSV files found in ./test")
else:
    print("Files:")
    for file in csv_files:
        print(file)

X_all, y_all = [], []

for file in csv_files:
    df = pd.read_csv(file)
    
    # Process each sensor separately
    for sensor_id, sensor_df in df.groupby("id"):
        gas = sensor_df["gas_resistance"].values
        hum = sensor_df["humidity"].values if "humidity" in sensor_df.columns else None
        temp = sensor_df["temperature"].values if "temperature" in sensor_df.columns else None
        labels = sensor_df["label"].values

        step = SEGMENT_SIZE - OVERLAP
        for start in range(0, len(sensor_df) - SEGMENT_SIZE + 1, step):
            end = start + SEGMENT_SIZE
            segment_gas = gas[start:end]
            segment_hum = hum[start:end] if hum is not None else None
            segment_temp = temp[start:end] if temp is not None else None
            
            feat = extract_features(segment_gas, segment_hum, segment_temp, sensor_id=sensor_id)
            X_all.append(feat[0])
            y_all.append(labels[end-1])

X_all = np.array(X_all)
y_all = np.array(y_all)

# Balance classes
unique, counts = np.unique(y_all, return_counts=True)
if len(unique) == 2:
    min_class = unique[np.argmin(counts)]
    max_class = unique[np.argmax(counts)]
    min_idx = np.where(y_all == min_class)[0]
    max_idx = np.where(y_all == max_class)[0]
    upsample_idx = resample(min_idx, replace=True, n_samples=len(max_idx), random_state=42)
    X_all = np.concatenate([X_all[max_idx], X_all[upsample_idx]], axis=0)
    y_all = np.concatenate([y_all[max_idx], y_all[upsample_idx]], axis=0)

# Encode labels
le = LabelEncoder()
y_all_enc = le.fit_transform(y_all)

# Train/test split
X_train, X_val, y_train, y_val = train_test_split(X_all, y_all_enc, test_size=0.2, stratify=y_all_enc, random_state=42)

# Train RandomForest
clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)

# Validation
y_pred = clf.predict(X_val)
from sklearn.metrics import classification_report, accuracy_score
print("📊 Validation Report:")
print(classification_report(y_val, y_pred, target_names=le.classes_))
print(f"Accuracy: {accuracy_score(y_val, y_pred)*100:.2f}%")

# Save model
joblib.dump({"model": clf, "classes": le.classes_}, MODEL_FILE)
print(f"✅ Model saved to {MODEL_FILE}")
