import os
import cv2
import streamlit as st
import tensorflow as tf
from PIL import Image

from main import predict_pneumonia
from gradcam import make_gradcam_heatmap, overlay_heatmap

# -----------------------------
# Streamlit Page Config
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pneumonia_model.h5")

st.set_page_config(
    page_title="AI Pneumonia Detection",
    page_icon="🫁",
    layout="wide"
)

# -----------------------------
# Custom CSS for Better UI
# -----------------------------
st.markdown("""
<style>
.main-title {
    font-size: 40px;
    font-weight: bold;
    color: #1f4e79;
    text-align: center;
}
.sub-title {
    font-size: 18px;
    text-align: center;
    color: #555;
    margin-bottom: 30px;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
}
.result-normal {
    color: #1e7e34;
    font-size: 24px;
    font-weight: bold;
}
.result-pneumonia {
    color: #c82333;
    font-size: 24px;
    font-weight: bold;
}
.footer {
    text-align: center;
    font-size: 13px;
    color: gray;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title Section
# -----------------------------
st.markdown('<div class="main-title">🫁 AI-Powered Pneumonia Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Deep Learning + Explainable AI (Grad-CAM)</div>', unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
model = load_model()
LAST_CONV_LAYER = "conv5_block16_concat"

# -----------------------------
# Upload Section
# -----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "📤 Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Prediction Section
# -----------------------------
if uploaded_file is not None:
    if not os.path.exists("uploads"):
        os.makedirs("uploads")

    image_path = os.path.join("uploads", uploaded_file.name)

    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    img = Image.open(image_path)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("Original X-ray")
        st.image(img, width=500)

    if st.button("🔍 Predict"):
        label, confidence = predict_pneumonia(image_path)

        # -----------------------------
        # Result Card
        # -----------------------------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        if label == "PNEUMONIA":
            st.markdown(f'<div class="result-pneumonia">⚠️ {label}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-normal">✅ {label}</div>', unsafe_allow_html=True)

        st.markdown("### 📊 Confidence Level")
        st.progress(int(confidence))
        st.markdown(f"**Confidence: {confidence:.2f}%**")

        st.markdown('</div>', unsafe_allow_html=True)

        # -----------------------------
        # Grad-CAM
        # -----------------------------
        heatmap = make_gradcam_heatmap(
            image_path,
            model,
            LAST_CONV_LAYER
        )

        cam_image = overlay_heatmap(image_path, heatmap)
        cam_image = cv2.cvtColor(cam_image, cv2.COLOR_BGR2RGB)

        with col2:
            st.markdown("### Grad-CAM Explanation")
            st.image(cam_image, width=500)

        # -----------------------------
        # Medical Message
        # -----------------------------
        if label == "PNEUMONIA":
            st.error("⚠️ Pneumonia detected. Please consult a medical professional.")
        else:
            st.success("✅ No Pneumonia detected.")

