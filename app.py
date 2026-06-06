"""
Task 5 — Local Deployment
Car Dent Detection — Streamlit Web App (Enhanced UI)
Run with: & "C:\Program Files\Python312\python.exe" -m streamlit run app.py
"""

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time
import os

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DentScan AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global font & background ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    /* ── Hero banner ── */
    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        padding: 40px;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 20px 60px rgba(0,0,0,0.5);
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(99,102,241,0.08) 0%, transparent 60%);
        pointer-events: none;
    }
    .hero h1 {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #818cf8, #c084fc, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 10px 0;
        letter-spacing: -1px;
    }
    .hero p {
        color: #94a3b8;
        font-size: 1.1rem;
        margin: 0;
        font-weight: 300;
    }
    .hero .badge {
        display: inline-block;
        background: rgba(99,102,241,0.15);
        border: 1px solid rgba(99,102,241,0.4);
        color: #818cf8;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 16px;
    }

    /* ── Upload zone ── */
    .upload-zone {
        background: linear-gradient(135deg, #1e1b4b, #1a1a2e);
        border: 2px dashed rgba(99,102,241,0.4);
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        transition: all 0.3s ease;
    }

    /* ── Result cards ── */
    .result-dent {
        background: linear-gradient(135deg, #450a0a, #7f1d1d);
        border: 1px solid #ef4444;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        box-shadow: 0 0 40px rgba(239,68,68,0.25);
        animation: pulse-red 2s infinite;
    }
    .result-healthy {
        background: linear-gradient(135deg, #052e16, #14532d);
        border: 1px solid #22c55e;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        box-shadow: 0 0 40px rgba(34,197,94,0.25);
        animation: pulse-green 2s infinite;
    }
    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 0 30px rgba(239,68,68,0.2); }
        50%       { box-shadow: 0 0 60px rgba(239,68,68,0.4); }
    }
    @keyframes pulse-green {
        0%, 100% { box-shadow: 0 0 30px rgba(34,197,94,0.2); }
        50%       { box-shadow: 0 0 60px rgba(34,197,94,0.4); }
    }
    .result-label {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 10px 0 6px 0;
        color: white;
    }
    .result-sub {
        color: rgba(255,255,255,0.7);
        font-size: 0.95rem;
        font-weight: 300;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: rgba(30, 27, 75, 0.6);
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #818cf8;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }

    /* ── Confidence bar ── */
    .conf-bar-bg {
        background: rgba(255,255,255,0.08);
        border-radius: 999px;
        height: 10px;
        margin: 12px 0;
        overflow: hidden;
    }
    .conf-bar-fill-dent {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #ef4444, #f97316);
        transition: width 0.8s ease;
    }
    .conf-bar-fill-healthy {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #22c55e, #10b981);
        transition: width 0.8s ease;
    }

    /* ── Warning box ── */
    .warn-box {
        background: rgba(234,179,8,0.1);
        border: 1px solid rgba(234,179,8,0.4);
        border-radius: 10px;
        padding: 14px 18px;
        color: #fbbf24;
        font-size: 0.88rem;
        margin-top: 16px;
    }

    /* ── Section headers ── */
    .section-title {
        color: #e2e8f0;
        font-size: 1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(99,102,241,0.2);
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29, #1a1a2e) !important;
        border-right: 1px solid rgba(99,102,241,0.2) !important;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        background: rgba(30,27,75,0.4);
        border-radius: 12px;
        padding: 10px;
        border: 1px solid rgba(99,102,241,0.2);
    }

    /* ── Divider ── */
    hr {
        border-color: rgba(99,102,241,0.15) !important;
    }

    /* ── Info box ── */
    .info-box {
        background: rgba(56,189,248,0.08);
        border: 1px solid rgba(56,189,248,0.25);
        border-radius: 10px;
        padding: 16px 20px;
        color: #7dd3fc;
        font-size: 0.9rem;
        text-align: center;
    }

    /* hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Model config ──────────────────────────────────────────────────────────
MODEL_PATH = r"c:/Users/User/Downloads/Telegram Desktop/coco_dataset/coco_dataset/outputs/best_custom_cnn.keras"
IMG_SIZE    = (96, 96)
CLASS_NAMES = ['Dent', 'Healthy']

@st.cache_resource(show_spinner=False)
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def predict(model, image: Image.Image):
    img  = image.convert('RGB').resize(IMG_SIZE)
    arr  = np.array(img, dtype=np.float32) / 255.0
    arr  = np.expand_dims(arr, axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    label      = 'Healthy' if prob > 0.5 else 'Dent'
    confidence = prob if label == 'Healthy' else 1.0 - prob
    return label, confidence, prob

# ── Hero ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="badge">🎓 BTEC Level 4 · Unit 15 · AI & Intelligent Systems</div>
    <h1>🚗 DentScan AI</h1>
    <p>Deep Learning-powered car surface defect detection using a custom CNN architecture</p>
</div>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────
with st.spinner("⚡ Initialising neural network..."):
    model = load_model()
st.markdown('<div class="info-box">✅ Custom CNN loaded and ready — <strong>1.35 MB</strong> · <strong>~190K parameters</strong> · <strong>96×96 input</strong></div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Main layout ───────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown('<div class="section-title">📤 Upload Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drag & drop or click to upload",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

    if uploaded:
        image = Image.open(uploaded)
        st.image(image, use_column_width=True, caption=f"📐 {image.size[0]} × {image.size[1]} px  ·  {uploaded.type}")

        # Thumbnail info
        st.markdown(f"""
        <div style="display:flex; gap:10px; margin-top:10px;">
            <div class="metric-card" style="flex:1">
                <div class="metric-value" style="font-size:1.1rem">{image.size[0]}px</div>
                <div class="metric-label">Width</div>
            </div>
            <div class="metric-card" style="flex:1">
                <div class="metric-value" style="font-size:1.1rem">{image.size[1]}px</div>
                <div class="metric-label">Height</div>
            </div>
            <div class="metric-card" style="flex:1">
                <div class="metric-value" style="font-size:1.1rem">{image.mode}</div>
                <div class="metric-label">Mode</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="upload-zone">
            <div style="font-size:3rem">📁</div>
            <div style="color:#64748b; font-size:0.9rem; margin-top:8px">
                Supports JPG, PNG, WEBP<br>
                <span style="color:#475569">Drop your car image here</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="section-title">🔍 Analysis Results</div>', unsafe_allow_html=True)

    if uploaded:
        image = Image.open(uploaded)

        with st.spinner("🧠 Running inference..."):
            t0 = time.time()
            label, confidence, raw_prob = predict(model, image)
            elapsed_ms = (time.time() - t0) * 1000

        # Result card
        if label == 'Dent':
            icon = "🔴"
            card_class = "result-dent"
            desc = "Surface defect detected on this vehicle."
            bar_class = "conf-bar-fill-dent"
        else:
            icon = "🟢"
            card_class = "result-healthy"
            desc = "No defects detected. Vehicle appears undamaged."
            bar_class = "conf-bar-fill-healthy"

        conf_pct = confidence * 100
        st.markdown(f"""
        <div class="{card_class}">
            <div style="font-size:3rem">{icon}</div>
            <div class="result-label">{label}</div>
            <div class="result-sub">{desc}</div>
            <div class="conf-bar-bg" style="margin-top:20px">
                <div class="{bar_class}" style="width:{conf_pct:.1f}%"></div>
            </div>
            <div style="color:rgba(255,255,255,0.5); font-size:0.82rem; margin-top:4px">
                Confidence: <strong style="color:white">{conf_pct:.1f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Metrics row
        st.markdown(f"""
        <div style="display:flex; gap:10px;">
            <div class="metric-card" style="flex:1">
                <div class="metric-value">{conf_pct:.1f}%</div>
                <div class="metric-label">Confidence</div>
            </div>
            <div class="metric-card" style="flex:1">
                <div class="metric-value">{elapsed_ms:.0f}ms</div>
                <div class="metric-label">Inference</div>
            </div>
            <div class="metric-card" style="flex:1">
                <div class="metric-value" style="font-size:1.1rem">96×96</div>
                <div class="metric-label">Input Size</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Probability breakdown
        st.markdown('<div class="section-title">📊 Class Probabilities</div>', unsafe_allow_html=True)
        dent_pct    = (1 - raw_prob) * 100
        healthy_pct = raw_prob * 100

        st.markdown(f"""
        <div style="margin-bottom:8px">
            <div style="display:flex; justify-content:space-between; color:#cbd5e1; font-size:0.88rem; margin-bottom:4px">
                <span>🔴 Dent</span><span>{dent_pct:.1f}%</span>
            </div>
            <div class="conf-bar-bg">
                <div class="conf-bar-fill-dent" style="width:{dent_pct:.1f}%"></div>
            </div>
        </div>
        <div>
            <div style="display:flex; justify-content:space-between; color:#cbd5e1; font-size:0.88rem; margin-bottom:4px">
                <span>🟢 Healthy</span><span>{healthy_pct:.1f}%</span>
            </div>
            <div class="conf-bar-bg">
                <div class="conf-bar-fill-healthy" style="width:{healthy_pct:.1f}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Low confidence warning
        if confidence < 0.65:
            st.markdown("""
            <div class="warn-box">
                ⚠️ <strong>Low confidence prediction.</strong> The model is uncertain about this image.
                It may be borderline or unlike training data. Manual inspection is recommended.
            </div>
            """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="height:400px; display:flex; align-items:center; justify-content:center;
                    background:rgba(30,27,75,0.3); border-radius:16px; border:1px solid rgba(99,102,241,0.15)">
            <div style="text-align:center; color:#475569">
                <div style="font-size:4rem">🔍</div>
                <div style="font-size:1rem; margin-top:12px; color:#64748b">
                    Upload an image to see results
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:20px 0 10px 0">
        <div style="font-size:2.5rem">🚗</div>
        <div style="font-weight:700; font-size:1.2rem; color:#818cf8">DentScan AI</div>
        <div style="color:#475569; font-size:0.78rem; margin-top:4px">Custom CNN · TensorFlow</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("**🧠 Model Architecture**")
    arch_data = {
        "Blocks": "3 × Conv2D",
        "Filters": "32 → 64 → 128",
        "Pooling": "GlobalAveragePooling2D",
        "Regularisation": "BatchNorm + Dropout",
        "Parameters": "~190K",
        "Model size": "1.35 MB",
        "Input": "96 × 96 × 3",
        "Output": "Sigmoid (binary)"
    }
    for k, v in arch_data.items():
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; padding:5px 0;
                    border-bottom:1px solid rgba(99,102,241,0.1); font-size:0.82rem">
            <span style="color:#64748b">{k}</span>
            <span style="color:#c084fc; font-weight:600">{v}</span>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("**📊 Test Set Performance**")
    perf = {
        "Accuracy":  ("69.29%", "#818cf8"),
        "Precision": ("51.53%", "#38bdf8"),
        "Recall":    ("47.42%", "#34d399"),
        "F1-Score":  ("49.39%", "#f472b6"),
    }
    for metric, (val, color) in perf.items():
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; align-items:center;
                    padding:6px 0; border-bottom:1px solid rgba(99,102,241,0.1)">
            <span style="color:#64748b; font-size:0.82rem">{metric}</span>
            <span style="color:{color}; font-weight:700; font-size:0.95rem">{val}</span>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("**⚠️ Limitations**")
    limits = [
        "CPU inference only",
        "96×96px input resolution",
        "Dataset: 68.5% Dent bias",
        "Not for real-time video",
        "Manual review for <65% conf"
    ]
    for l in limits:
        st.markdown(f"<div style='color:#475569; font-size:0.8rem; padding:3px 0'>• {l}</div>",
                    unsafe_allow_html=True)

    st.divider()
    st.markdown("""
    <div style="text-align:center; color:#334155; font-size:0.75rem; padding:10px 0">
        BTEC Level 4 HNC · Unit 15<br>Defect Detection Assignment
    </div>
    """, unsafe_allow_html=True)