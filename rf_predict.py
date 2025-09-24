# import os
# import serial
# import threading
# import sys
# from collections import deque
# import pandas as pd
# import numpy as np
# from dash import Dash, dcc, html
# from dash.dependencies import Input, Output
# from datetime import datetime
# import joblib
# from rf_extractor import extract_features, SEGMENT_SIZE

# # ---------------- CONFIG ----------------
# # SERIAL_PORT = "/dev/cu.usbserial-0001"
# SERIAL_PORT = "/dev/cu.usbserial-0289722F"
# BAUDRATE = 115200
# MAX_BUFFER_LINES = 50000

# header = ["id","index","millis","gas_index","mes_index",
#           "temperature","pressure","humidity","gas_resistance","status"]

# serial_lock = threading.Lock()
# serial_buffer = deque(maxlen=MAX_BUFFER_LINES)
# segment_buffer = deque(maxlen=SEGMENT_SIZE)
# predictions_buffer = deque(maxlen=MAX_BUFFER_LINES)  # store predictions for plotting
# current_prediction = None
# current_confidence = None
# start_time = datetime.now()

# # ---------------- LOAD MODEL ----------------
# MODEL_FILE = "rf_model.pkl"
# checkpoint = joblib.load(MODEL_FILE)
# model = checkpoint["model"]
# classes = checkpoint["classes"]

# # ---------------- SERIAL READER ----------------
# def serial_reader():
#     global current_prediction, current_confidence

#     try:
#         ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0.5)
#     except Exception as e:
#         print(f"[serial_reader] Error opening {SERIAL_PORT}: {e}")
#         sys.exit(1)

#     while True:
#         try:
#             line_bytes = ser.readline()
#             if not line_bytes: continue
#             line = line_bytes.decode("utf-8", errors="ignore").strip()
#             if not line: continue
#             parts = [p.strip() for p in line.split(",")]
#             if len(parts) < len(header): continue
#             row = {col: parts[i] for i, col in enumerate(header)}
#             if row.get("status", "").lower() != "b0": continue

#             try:
#                 gas_resistance = float(row["gas_resistance"])
#                 humidity = float(row["humidity"]) if "humidity" in row else 0.0
#                 temperature = float(row["temperature"]) if "temperature" in row else 0.0
#             except: continue

#             segment_buffer.append((gas_resistance, humidity, temperature))
#             if len(segment_buffer) < SEGMENT_SIZE: continue

#             # ---------------- Predict ----------------
#             gas_arr = np.array([x[0] for x in segment_buffer])
#             hum_arr = np.array([x[1] for x in segment_buffer])
#             temp_arr = np.array([x[2] for x in segment_buffer])
#             features = extract_features(gas_arr, hum_arr, temp_arr)
#             pred_label = model.predict(features)[0]
#             current_prediction = classes[pred_label]

#             # Optional: get confidence
#             if hasattr(model, "predict_proba"):
#                 current_confidence = float(np.max(model.predict_proba(features)[0]))
#             else:
#                 current_confidence = 1.0

#             # Save for plotting
#             timestamp = float(row["millis"])
#             with serial_lock:
#                 serial_buffer.append({
#                     "millis": timestamp,
#                     "gas_resistance": gas_resistance,
#                     "humidity": humidity,
#                     "temperature": temperature,
#                     "pressure": float(row["pressure"])
#                 })
#                 predictions_buffer.append({
#                     "millis": timestamp,
#                     "prediction": current_prediction
#                 })

#             print(f"[PREDICT] {current_prediction} ({current_confidence:.2f})")

#         except Exception as e:
#             print("[serial_reader] Error:", e)

# # ---------------- DASH APP ----------------
# app = Dash(__name__)
# app.layout = html.Div([
#     html.H2("BME688 Live RF Prediction", style={"color":"white","textAlign":"center"}),
#     html.Div(id="current-prediction-display", style={
#         "backgroundColor":"#10b981","color":"white","padding":"10px",
#         "borderRadius":"8px","textAlign":"center","margin":"10px auto","width":"400px","fontSize":"20px"
#     }),
#     dcc.Graph(id="live-graph"),
#     dcc.Interval(id="interval-refresh", interval=1000, n_intervals=0)
# ], style={"backgroundColor":"#111","padding":"20px"})

# @app.callback(
#     [Output("current-prediction-display","children"),
#      Output("live-graph","figure")],
#     Input("interval-refresh","n_intervals")
# )
# def update_dashboard(n):
#     import plotly.graph_objects as go
#     from plotly.subplots import make_subplots

#     with serial_lock:
#         df = pd.DataFrame(list(serial_buffer))
#         df_pred = pd.DataFrame(list(predictions_buffer))

#     if df.empty:
#         return "None", go.Figure()

#     df["timestamp"] = start_time + pd.to_timedelta(df["millis"], unit="ms")
#     df_pred["timestamp"] = start_time + pd.to_timedelta(df_pred["millis"], unit="ms")

#     fig = make_subplots(rows=1, cols=1)
#     # Gas resistance line
#     fig.add_trace(go.Scatter(
#         x=df["timestamp"], y=df["gas_resistance"], mode="lines+markers",
#         name="Gas Resistance", line=dict(color="#00FFFF")
#     ))

#     # Prediction markers
#     if not df_pred.empty:
#         colors = {"ar": "green", "cigarro": "red"}
#         fig.add_trace(go.Scatter(
#             x=df_pred["timestamp"], y=df["gas_resistance"].iloc[-len(df_pred):],
#             mode="markers",
#             marker=dict(size=6, color=[colors.get(p, "white") for p in df_pred["prediction"]]),
#             name="Predictions",
#             opacity=0.8
#         ))

#     fig.update_layout(template="plotly_dark", hovermode="x unified",
#                       title="Gas Resistance + RF Prediction")
#     fig.update_yaxes(title_text="Gas Resistance (Ω, log)", type="log")
#     fig.update_xaxes(title_text="Time")

#     if current_prediction:
#         fig.add_annotation(
#             text=f"Prediction: {current_prediction} ({current_confidence:.2f})",
#             x=df["timestamp"].max(),
#             y=df["gas_resistance"].min(),
#             xanchor="right", yanchor="bottom",
#             showarrow=False,
#             font=dict(size=14,color="white"),
#             bgcolor="rgba(16,185,129,0.7)",
#             borderpad=4
#         )

#     return f"{current_prediction} ({current_confidence:.2f})" if current_prediction else "None", fig

# # ---------------- MAIN ----------------
# if __name__ == "__main__":
#     threading.Thread(target=serial_reader, daemon=True).start()
#     app.run(debug=True, use_reloader=False)


import os
import serial
import threading
import sys
from collections import deque, defaultdict
import pandas as pd
import numpy as np
from dash import Dash, dcc, html
from dash.dependencies import Input, Output
from datetime import datetime
import joblib
from rf_extractor import extract_features, SEGMENT_SIZE

# ---------------- CONFIG ----------------
SERIAL_PORT = "/dev/cu.usbserial-0289722F"
BAUDRATE = 115200
MAX_BUFFER_LINES = 5000

header = ["id","index","millis","gas_index","mes_index",
          "temperature","pressure","humidity","gas_resistance","status"]

serial_lock = threading.Lock()

# Buffers per sensor ID
serial_buffer = defaultdict(lambda: deque(maxlen=MAX_BUFFER_LINES))
segment_buffer = defaultdict(lambda: deque(maxlen=SEGMENT_SIZE))
predictions_buffer = defaultdict(lambda: deque(maxlen=MAX_BUFFER_LINES))
current_prediction = defaultdict(lambda: None)
current_confidence = defaultdict(lambda: None)

start_time = datetime.now()

# ---------------- LOAD MODEL ----------------
MODEL_FILE = "rf_model.pkl"
checkpoint = joblib.load(MODEL_FILE)
model = checkpoint["model"]
classes = checkpoint["classes"]

# ---------------- SERIAL READER ----------------
def serial_reader():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0.5)
    except Exception as e:
        print(f"[serial_reader] Error opening {SERIAL_PORT}: {e}")
        sys.exit(1)

    while True:
        try:
            line_bytes = ser.readline()
            if not line_bytes: continue
            line = line_bytes.decode("utf-8", errors="ignore").strip()
            if not line: continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < len(header): continue
            row = {col: parts[i] for i, col in enumerate(header)}
            if row.get("status", "").lower() != "b0": continue

            try:
                sensor_id = row["id"]
                gas_resistance = float(row["gas_resistance"])
                humidity = float(row["humidity"]) if "humidity" in row else 0.0
                temperature = float(row["temperature"]) if "temperature" in row else 0.0
                pressure = float(row["pressure"]) if "pressure" in row else 0.0
                millis = float(row["millis"])
            except:
                continue

            # Append to buffer
            segment_buffer[sensor_id].append((gas_resistance, humidity, temperature))
            if len(segment_buffer[sensor_id]) < SEGMENT_SIZE: 
                continue

            # Predict
            gas_arr = np.array([x[0] for x in segment_buffer[sensor_id]])
            hum_arr = np.array([x[1] for x in segment_buffer[sensor_id]])
            temp_arr = np.array([x[2] for x in segment_buffer[sensor_id]])
            features = extract_features(gas_arr, hum_arr, temp_arr, sensor_id)
            pred_label = model.predict(features)[0]
            current_prediction[sensor_id] = classes[pred_label]

            if hasattr(model, "predict_proba"):
                current_confidence[sensor_id] = float(np.max(model.predict_proba(features)[0]))
            else:
                current_confidence[sensor_id] = 1.0

            with serial_lock:
                serial_buffer[sensor_id].append({
                    "millis": millis,
                    "gas_resistance": gas_resistance,
                    "humidity": humidity,
                    "temperature": temperature,
                    "pressure": pressure
                })
                predictions_buffer[sensor_id].append({
                    "millis": millis,
                    "prediction": current_prediction[sensor_id]
                })

            print(f"[{sensor_id}] {current_prediction[sensor_id]} ({current_confidence[sensor_id]:.2f})")

        except Exception as e:
            print("[serial_reader] Error:", e)

# ---------------- DASH APP ----------------
app = Dash(__name__)

app.layout = html.Div([
    html.H2("BME688 Live RF Prediction (8 sensors)", style={"color":"white","textAlign":"center"}),
    html.Div(id="sensor-predictions", style={"display":"grid","gridTemplateColumns":"repeat(4, 1fr)","gap":"10px"}),
    dcc.Graph(id="live-graph", style={"height":"80vh"}),
    dcc.Interval(id="interval-refresh", interval=1000, n_intervals=0)
], style={"backgroundColor":"#111","padding":"20px"})


@app.callback(
    [Output("sensor-predictions","children"),
     Output("live-graph","figure")],
    Input("interval-refresh","n_intervals")
)
def update_dashboard(n):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    with serial_lock:
        sensor_ids = list(serial_buffer.keys())
        dfs = {sid: pd.DataFrame(list(serial_buffer[sid])) for sid in sensor_ids}
        preds = {sid: pd.DataFrame(list(predictions_buffer[sid])) for sid in sensor_ids}

    if not sensor_ids:
        return ["No sensors"], go.Figure()

    # Build prediction cards
    cards = []
    for sid in sensor_ids:
        pred_text = "None"
        if current_prediction[sid]:
            pred_text = f"{current_prediction[sid]} ({current_confidence[sid]:.2f})"
        color_map = {"ar":"green", "cigarro":"red"}
        cards.append(html.Div([
            html.H4(f"Sensor {sid}", style={"color":"white"}),
            html.Div(pred_text, style={
                "backgroundColor": color_map.get(current_prediction[sid], "#10b981"),
                "color":"white","padding":"6px","borderRadius":"6px",
                "textAlign":"center","fontSize":"16px"
            })
        ], style={"backgroundColor":"#222","padding":"10px","borderRadius":"8px"}))


    # Build plots grid
    rows = int(np.ceil(len(sensor_ids)/2))
    cols = 2 if len(sensor_ids) > 1 else 1
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"Sensor {sid}" for sid in sensor_ids])

    for idx, sid in enumerate(sensor_ids):
        df = dfs[sid]
        df_pred = preds[sid]
        if df.empty: continue

        df["timestamp"] = start_time + pd.to_timedelta(df["millis"], unit="ms")
        if not df_pred.empty:
            df_pred["timestamp"] = start_time + pd.to_timedelta(df_pred["millis"], unit="ms")

        row = idx//cols + 1
        col = idx%cols + 1

        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["gas_resistance"], mode="lines",
            name=f"Gas {sid}", line=dict(color="#00FFFF")
        ), row=row, col=col)
        
        if not df_pred.empty:
            colors = {"ar": "green", "cigarro": "red"}
            latest_idx = -1  # last point
            fig.add_trace(go.Scatter(
                x=df_pred["timestamp"], y=df["gas_resistance"].iloc[-len(df_pred):],
                mode="markers",
                marker=dict(
                    size=[6]*(len(df_pred)-1) + [20],  # bigger marker for latest
                    color=[colors.get(p, "white") for p in df_pred["prediction"]]
                ),
                name=f"Preds {sid}", opacity=0.9
            ), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=[None], y=[None],  # invisible in the plot
                mode="markers",
                marker=dict(size=15, color=colors.get(current_prediction[sid], "white"), symbol="square"),
                name=f"Pred {sid}"
            )) 
    
              

        # legend_colors = {"ar": "green", "cigarro": "red"}
        # for idx, sid in enumerate(sensor_ids):
        #     # Add a small scatter as a square indicator
        #     fig.add_trace(go.Scatter(
        #         x=[None], y=[None],  # invisible in the plot
        #         mode="markers",
        #         marker=dict(size=15, color=legend_colors.get(current_prediction[sid], "white"), symbol="square"),
        #         name=f"Pred {sid}"
        #     ))  
    fig.update_layout(template="plotly_dark", hovermode="x unified", height=800)
    fig.update_yaxes(title_text="Gas Resistance (Ω, log)", type="log")
    fig.update_xaxes(title_text="Time")

    return cards, fig

# ---------------- MAIN ----------------
if __name__ == "__main__":
    threading.Thread(target=serial_reader, daemon=True).start()
    app.run(debug=True, use_reloader=False)
