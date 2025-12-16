"""
Crowd Management Dash App — Smart LSTM/MLP
- Arabic UI
- Normalized Data for better AI training
- Zone A Color: Black (with white contrast borders)
- Fixed Reset Logic & Tooltips
- Embedded alarm sound when zone becomes RED (no external file)
"""

import random
import time
import json
import pickle
from collections import deque
import numpy as np
from dash import Dash, dcc, html, Input, Output, State, callback_context
import plotly.graph_objs as go
import os

# -----------------------
# TensorFlow detection
# -----------------------
USE_TF = False
MODEL_FILE = "model.h5"
NP_MODEL_FILE = "np_model.pkl"

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.optimizers import Adam

    USE_TF = True
except Exception as e:
    print("TensorFlow not available — using NumPy MLP fallback.", e)
    USE_TF = False

# -----------------------
# Config
# -----------------------
ZONES = ["Zone A", "Zone B", "Zone C"]
DENSITY_THRESHOLD = 5
SEQ_LEN = 12
PRED_HORIZON = 5
ONLINE_BATCH = 8
LR = 0.01
CHART_HISTORY = 30
LAST_ENTRANTS_MAX = 3
MAX_CAPACITY = 30.0  # Normalization factor

first_names = ["Abdulmajeed", "Farah", "Masood", "Sara", "Abdulrahman", "Yara", "Nora", "Omar", "Ali", "Malak"]
last_names = ["Alawi", "Ahmed", "Khalid", "Nasser", "Younes", "Sami", "Hadi", "Rami"]


# -----------------------
# Random name generator
# -----------------------
def generate_random_names(n=1):
    names = []
    for _ in range(n):
        first = random.choice(first_names)
        last = random.choice(last_names)
        names.append(f"{first} {last}")
    return names if n > 1 else names[0]


def log_event_local(path, event):
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


# -----------------------
# Global state
# -----------------------
zones = {z: 0 for z in ZONES}
total_people = 0
current_zone = ZONES[0]
events = []
seq_buffer = deque(maxlen=SEQ_LEN + PRED_HORIZON + 10)
chart_history = {z: deque(maxlen=CHART_HISTORY) for z in ZONES}
last_entrants = {z: deque(maxlen=LAST_ENTRANTS_MAX) for z in ZONES}

# Initialize buffers
for _ in range(SEQ_LEN + PRED_HORIZON):
    seq_buffer.append([0] * len(ZONES))
    for z in ZONES:
        chart_history[z].append(0)

# -----------------------
# Model Logic
# -----------------------
model = None
n_zones = len(ZONES)

if USE_TF:
    if os.path.exists(MODEL_FILE):
        try:
            model = load_model(MODEL_FILE)
            print("Loaded existing LSTM model")
        except:
            pass

    if model is None:
        model = Sequential([
            LSTM(64, input_shape=(SEQ_LEN, n_zones), return_sequences=False),
            Dense(64, activation="relu"),
            Dense(PRED_HORIZON * n_zones, activation="linear")
        ])
        model.compile(optimizer=Adam(LR), loss="mse")
else:
    # NumPy Fallback
    in_dim = SEQ_LEN * n_zones
    out_dim = PRED_HORIZON * n_zones
    # Initialize weights
    np.random.seed(42)
    W1 = np.random.randn(in_dim, 128) * 0.1
    b1 = np.zeros((1, 128))
    W2 = np.random.randn(128, out_dim) * 0.1
    b2 = np.zeros((1, out_dim))

    if os.path.exists(NP_MODEL_FILE):
        try:
            with open(NP_MODEL_FILE, "rb") as f:
                W1, b1, W2, b2 = pickle.load(f)
            print("Loaded existing NumPy MLP model")
        except:
            pass


# -----------------------
# AI Helper functions
# -----------------------
def prepare_training_data_from_buffer(buf):
    arr = np.array(buf)
    arr = arr / MAX_CAPACITY  # Normalize

    T, n_z = arr.shape
    X_list, Y_list = [], []
    for i in range(T - SEQ_LEN - PRED_HORIZON + 1):
        X_list.append(arr[i: i + SEQ_LEN])
        Y_list.append(arr[i + SEQ_LEN: i + SEQ_LEN + PRED_HORIZON].reshape(-1))

    if not X_list:
        return None, None

    start = max(0, len(X_list) - ONLINE_BATCH)
    return np.array(X_list[start:]), np.array(Y_list[start:])


def train_online(Xs, Ys):
    global model, W1, b1, W2, b2
    if Xs is None: return

    if USE_TF:
        try:
            model.fit(Xs, Ys, epochs=1, verbose=0)
        except:
            pass
    else:
        # NumPy Manual Backprop
        lr = LR
        for _ in range(3):
            X_flat = Xs.reshape(Xs.shape[0], -1)
            h = np.tanh(np.dot(X_flat, W1) + b1)
            y_pred = np.dot(h, W2) + b2
            err = y_pred - Ys
            d_y = 2 * err / err.shape[0]

            W2 -= lr * np.dot(h.T, d_y)
            b2 -= lr * d_y.sum(axis=0, keepdims=True)
            dh = np.dot(d_y, W2.T) * (1 - h ** 2)
            W1 -= lr * np.dot(X_flat.T, dh)
            b1 -= lr * dh.sum(axis=0, keepdims=True)


def predict_from_model(X_recent):
    global model, W1, b1, W2, b2
    X_norm = X_recent / MAX_CAPACITY

    if USE_TF:
        pred_norm = model.predict(X_norm, verbose=0).reshape(PRED_HORIZON, -1)
    else:
        X_flat = X_norm.reshape(1, -1)
        h = np.tanh(np.dot(X_flat, W1) + b1)
        pred_norm = np.dot(h, W2) + b2
        pred_norm = pred_norm.reshape(PRED_HORIZON, -1)

    return np.maximum(pred_norm * MAX_CAPACITY, 0.0)


def smart_assign_zone(zones, pred_mean, current_zone):
    safe_zones = [z for i, z in enumerate(ZONES)
                  if zones[z] < DENSITY_THRESHOLD and pred_mean[i] < DENSITY_THRESHOLD]
    if safe_zones:
        if current_zone in safe_zones: return current_zone
        return min(safe_zones, key=lambda z: zones[z])
    return min(ZONES, key=lambda z: zones[z])


def get_smooth_color(value):
    ratio = min(value / (2 * DENSITY_THRESHOLD), 1.0)
    if ratio < 0.5:
        t = ratio / 0.5
        r, g, b = int(46 + t * (241 - 46)), int(204 + t * (196 - 204)), int(113 + t * (15 - 113))
    else:
        t = (ratio - 0.5) / 0.5
        r, g, b = int(241 + t * (231 - 241)), int(196 + t * (76 - 196)), int(15 + t * (60 - 15))
    return f"rgb({r},{g},{b})"


def card_style_smooth(zone_name, current_count, pred_mean_value):
    weighted_count = 0.6 * current_count + 0.4 * pred_mean_value
    color = get_smooth_color(weighted_count)
    try:
        r, g, b = [int(x) for x in color.strip("rgb()").split(",")]
        brightness = (r * 299 + g * 587 + b * 114) / 1000
    except:
        brightness = 0

    text_color = "black" if brightness > 140 else "white"
    last_names_text = ", ".join(last_entrants[zone_name]) if last_entrants[zone_name] else "..."

    return {
        "padding": "15px", "backgroundColor": color, "color": text_color,
        "borderRadius": "20px", "boxShadow": "0 6px 20px rgba(0,0,0,0.25)",
        "transition": "all 0.3s ease", "textAlign": "center", "cursor": "pointer",
        "title": f"آخر الزوار: {last_names_text}"
    }


# -----------------------
# Charts (Fixed for visibility)
# -----------------------
def build_zone_figure_live(chart_history):
    fig = go.Figure()

    # Zone A = Black (#000000), Zone B = Dark Gray, Zone C = Gray
    colors = ["#000000", "#4A4A4A", "#7A7A7A"]

    for i, z in enumerate(ZONES):
        line_color = colors[i]
        marker_border = "white" if line_color == "#000000" else "white"
        marker_border_width = 2 if line_color == "#000000" else 1

        fig.add_trace(go.Scatter(
            x=list(range(len(chart_history[z]))),
            y=list(chart_history[z]),
            mode='lines+markers',
            name=z,
            line=dict(color=line_color, width=4, shape='spline', smoothing=0.5),
            marker=dict(size=8, color=line_color, line=dict(width=marker_border_width, color=marker_border))
        ))

    fig.update_layout(
        template="plotly_dark",
        title="العدد الحالي في كل منطقة",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', title="عدد الحجاج"),
        xaxis=dict(title="الزمن"),
        hoverlabel=dict(
            bgcolor="rgba(20, 20, 20, 0.9)",  # Dark background for tooltip
            font_color="white",  # White text for readability
            font_size=14
        ),
        legend=dict(orientation="h", y=1.02, x=1, bgcolor="rgba(0,0,0,0)")
    )
    return fig


def build_prediction_figure(pred_mean):
    fig = go.Figure(data=[go.Bar(
        x=ZONES, y=list(pred_mean),
        text=[f"{v:.1f}" for v in pred_mean], textposition="auto",
        marker_color=[get_smooth_color(v) for v in pred_mean],
        marker_line_color='rgba(0,0,0,0.2)', marker_line_width=1.5
    )])
    fig.update_layout(
        template="plotly_dark",
        title=f"تنبؤ الشبكة ({PRED_HORIZON} ثواني قادمة)",
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=35, b=10),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)')
    )
    return fig


# -----------------------
# Embedded alarm sound (base64 data URI)
# -----------------------
# هذه سلسلة بيانات صوتية قصيرة (WAV) مشفرة base64 — مضمنة داخل الكود بدون ملفات خارجية.
# ملاحظة: جودة الصوت بسيطة (تنبيه قصير). يمكن استبدال هذه السلسلة بملف آخر مشفر base64 إذا رغبت.
# Base64 الصوت كما هو
ALARM_WAV_BASE64 = (
    "data:audio/wav;base64,"
    "UklGRkwAAABXQVZFZm10IBAAAAABAAEAgD4AAIA+AAACABAAZGF0YQAAAAA/////wAAAP///wAA"
    "/////wAAAP///wAAAP///wAAAP///wAAAP///wAAAP///wAAAP///wAAAP///wAAAP///wAAAP//"
    "AP///wAA/////wAA/////wAA/////wAA/////wAA/////wAA/////wAA"
)
# -----------------------
# Layout
# -----------------------
external_stylesheets = ["https://cdn.jsdelivr.net/npm/bootswatch@5.1.3/dist/darkly/bootstrap.min.css"]
app = Dash(__name__, external_stylesheets=external_stylesheets)
server = app.server

app.layout = html.Div([
    html.Div([
        html.H2("نظام إدارة الحشود الذكي", style={"margin": "0", "padding": "8px 0"}),
        html.Div(id="status-line")
    ], className="container", style={"padding": "12px 20px"}),

    html.Div(className="container", children=[html.Div(className="row", children=[
        # Left Control Panel
        html.Div(className="col-md-4", children=[
            html.Div(className="card", style={"padding": "15px", "marginBottom": "12px", "borderRadius": "20px",
                                              "boxShadow": "0 6px 20px rgba(0,0,0,0.25)"}, children=[
                html.H5("التحكم"),
                html.Div([html.Button("دخول", id="entry-btn", n_clicks=0, className="btn btn-success me-2"),
                          html.Button("خروج", id="exit-btn", n_clicks=0, className="btn btn-danger me-2")],
                         style={"marginBottom": "10px"}),
                html.Div([html.Button("تغيير المنطقة", id="zone-btn", n_clicks=0, className="btn btn-secondary me-2"),
                          html.Button("إعادة التعيين", id="reset-btn", n_clicks=0, className="btn btn-dark ms-2"),
                          html.Button("مسح السجل", id="clear-log-btn", n_clicks=0, className="btn btn-warning ms-2")],
                         style={"marginBottom": "12px"}),
                dcc.Dropdown(id="zone-dropdown", options=[{"label": z, "value": z} for z in ZONES], value=current_zone,
                             clearable=False, style={"marginTop": "8px", "color": "black"})
            ]),
            html.Div(className="card",
                     style={"padding": "15px", "textAlign": "center", "borderRadius": "20px", "marginBottom": "12px"},
                     children=[
                         html.H6("الإجمالي"), html.H3(id="total-people", children="0")
                     ]),
            html.Div(className="card",
                     style={"padding": "12px", "height": "200px", "overflowY": "scroll", "borderRadius": "20px"},
                     children=[
                         html.H6("السجل"), html.Div(id="event-log")
                     ])
        ]),
        # Right Graphs Panel
        html.Div(className="col-md-8", children=[
            html.Div(className="card", style={"padding": "12px", "marginBottom": "12px", "borderRadius": "20px"},
                     children=[
                         dcc.Graph(id="zone-graph", config={"displayModeBar": False})
                     ]),
            html.Div(className="card", style={"padding": "12px", "marginBottom": "12px", "borderRadius": "20px"},
                     children=[
                         dcc.Graph(id="prediction-graph", config={"displayModeBar": False})
                     ]),
            html.Div(className="row", children=[
                html.Div(className="col-4", children=[
                    html.Div(className="card text-center", id="zone-a-card", style={"padding": "15px"},
                             children=[html.H6("Zone A"), html.H4(id="zone-a-count", children="0")])]),
                html.Div(className="col-4", children=[
                    html.Div(className="card text-center", id="zone-b-card", style={"padding": "15px"},
                             children=[html.H6("Zone B"), html.H4(id="zone-b-count", children="0")])]),
                html.Div(className="col-4", children=[
                    html.Div(className="card text-center", id="zone-c-card", style={"padding": "15px"},
                             children=[html.H6("Zone C"), html.H4(id="zone-c-count", children="0")])])
            ])
        ])
    ])], style={"padding": "20px"}),

    dcc.Store(id="zones-store", data=zones),
    dcc.Store(id="people-store", data=total_people),
    dcc.Store(id="current-zone-store", data=current_zone),
    dcc.Store(id="event-store", data=events),
    # alarm-store can be used for client-side logic if extended later
    dcc.Store(id="alarm-store", data=False),
    dcc.Interval(id="interval-update", interval=1000, n_intervals=0)
])


# -----------------------
# Callback
# -----------------------
@app.callback(
    Output("zone-graph", "figure"),
    Output("prediction-graph", "figure"),
    Output("status-line", "children"),
    Output("zones-store", "data"),
    Output("people-store", "data"),
    Output("current-zone-store", "data"),
    Output("total-people", "children"),
    Output("zone-a-count", "children"),
    Output("zone-b-count", "children"),
    Output("zone-c-count", "children"),
    Output("zone-a-card", "style"),
    Output("zone-b-card", "style"),
    Output("zone-c-card", "style"),
    Output("event-store", "data"),
    Output("event-log", "children"),
    Output("alarm-store", "data"),
    Input("entry-btn", "n_clicks"),
    Input("exit-btn", "n_clicks"),
    Input("zone-btn", "n_clicks"),
    Input("reset-btn", "n_clicks"),
    Input("clear-log-btn", "n_clicks"),
    Input("interval-update", "n_intervals"),
    State("zone-dropdown", "value"),
    State("zones-store", "data"),
    State("people-store", "data"),
    State("current-zone-store", "data"),
    State("event-store", "data")
)
def main_callback(entry, exit_btn, zone_btn, reset, clear, n_int, sel_zone, z_data, p_data, cur_z, ev_data):
    global zones, total_people, current_zone, seq_buffer, events, chart_history, model, W1, b1, W2, b2, last_entrants

    ctx = callback_context
    triggered = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else None

    zones = z_data.copy() if z_data else zones
    total_people = p_data or total_people
    current_zone = cur_z or current_zone
    events = ev_data.copy() if ev_data else events

    if triggered == "clear-log-btn":
        events = []

    if triggered == "reset-btn":
        zones = {z: 0 for z in ZONES}
        total_people = 0
        current_zone = ZONES[0]
        events.append({"time": time.strftime("%H:%M:%S"), "desc": "تم إعادة التعيين"})
        for z in ZONES:
            chart_history[z] = deque([0] * CHART_HISTORY, maxlen=CHART_HISTORY)
            last_entrants[z].clear()
        seq_buffer.clear()
        for _ in range(SEQ_LEN + PRED_HORIZON):
            seq_buffer.append([0] * len(ZONES))

    # Prediction
    if len(seq_buffer) >= SEQ_LEN:
        X_rec = np.array(list(seq_buffer)[-SEQ_LEN:]).reshape(1, SEQ_LEN, len(ZONES)).astype(np.float32)
        pred_mean = predict_from_model(X_rec).mean(axis=0)
    else:
        pred_mean = [0] * len(ZONES)

    # Actions
    if triggered == "entry-btn":
        target = smart_assign_zone(zones, pred_mean, current_zone)
        zones[target] += 1;
        total_people += 1
        name = generate_random_names()
        last_entrants[target].append(name)
        events.append({"time": time.strftime("%H:%M:%S"), "desc": f"دخول: {name} ({target})"})

    elif triggered == "exit-btn" and total_people > 0:
        if zones.get(current_zone, 0) > 0:
            zones[current_zone] -= 1;
            total_people -= 1
        name = generate_random_names()
        events.append({"time": time.strftime("%H:%M:%S"), "desc": f"خروج: {name} ({current_zone})"})

    elif triggered == "zone-btn" and sel_zone in ZONES:
        current_zone = sel_zone
        events.append({"time": time.strftime("%H:%M:%S"), "desc": f"تغيير إلى {current_zone}"})

    # Simulation
    if triggered == "interval-update":
        if random.random() < 0.6:  # Sim Entry
            target = smart_assign_zone(zones, pred_mean, current_zone)
            zones[target] += 1;
            total_people += 1
            name = generate_random_names()
            last_entrants[target].append(name)
            events.append({"time": time.strftime("%H:%M:%S"), "desc": f"محاكاة دخول: {name} ({target})"})
        if random.random() < 0.35 and total_people > 0:  # Sim Exit
            z2 = random.choice(ZONES)
            if zones[z2] > 0:
                zones[z2] -= 1;
                total_people -= 1
                name = generate_random_names()
                events.append({"time": time.strftime("%H:%M:%S"), "desc": f"محاكاة خروج: {name} ({z2})"})

    # Update Data
    for z in ZONES: chart_history[z].append(zones[z])
    seq_buffer.append([zones[z] for z in ZONES])
    Xs, Ys = prepare_training_data_from_buffer(seq_buffer)
    train_online(Xs, Ys)

    # Determine alarm: use weighted_count >= 2 * DENSITY_THRESHOLD as "red"
    alarm_zones = []
    for i, z in enumerate(ZONES):
        weighted = 0.6 * zones[z] + 0.4 * pred_mean[i]
        if weighted >= 2 * DENSITY_THRESHOLD:
            alarm_zones.append(z)
    alarm_on = len(alarm_zones) > 0

    # UI Returns
    fig_zone = build_zone_figure_live(chart_history)
    fig_pred = build_prediction_figure(pred_mean)
    event_disp = [html.Div(f"{e['time']} — {e['desc']}") for e in reversed(events[-60:])]

    status = f"المنطقة: {current_zone} | حجاج: {total_people} | AI: {'LSTM' if USE_TF else 'NumPy'}"
    styles = [card_style_smooth(z, zones[z], pred_mean[i]) for i, z in enumerate(ZONES)]

    # Build status-line children — include audio element (autoPlay + loop) when alarm_on
    if alarm_on:
        # embedded audio element uses base64 WAV above
        audio_el = html.Audio(src=ALARM_WAV_BASE64, autoPlay=True, loop=True, controls=False)
        status_children = [html.Span(status), html.Span(" "), audio_el,
                           html.Span(f"  🚨 إنذار: {', '.join(alarm_zones)}", style={"marginLeft": "10px", "color": "red"})]
    else:
        status_children = html.Span(status)

    return (fig_zone, fig_pred, status_children, zones, total_people, current_zone, str(total_people),
            zones["Zone A"], zones["Zone B"], zones["Zone C"],
            styles[0], styles[1], styles[2], events, event_disp, alarm_on)


if __name__ == "__main__":
    app.run(debug=True)