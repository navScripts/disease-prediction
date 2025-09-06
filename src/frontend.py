import streamlit as st
import requests
import base64
from io import BytesIO
from PIL import Image

# FastAPI backend URL
API_URL = "http://127.0.0.1:8000/predict"

# Page config
st.set_page_config(page_title="🧬 Disease Prediction", page_icon="⚕️", layout="centered")

st.title("🧬 AI Medical Image Disease Prediction")
st.markdown("Upload a medical image and let the AI classify it and show heatmap 🔥")

uploaded_file = st.file_uploader("📂 Upload your medical image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # --- FIX #1 IS HERE ---
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict", use_container_width=True):
        with st.spinner("🧠 The AI is analyzing the image... Please wait."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = requests.post(API_URL, files=files, timeout=30)
                response.raise_for_status()

                result = response.json()

                prediction = result["prediction"]
                confidence = round(result["confidence"] * 100, 2)
                probs = result["probabilities"]

                st.success(f"✅ Prediction: **{prediction}**")
                st.progress(int(confidence))
                st.write(f"**Confidence:** {confidence}%")

                st.subheader("📊 Class Probabilities")
                st.bar_chart(probs)

                st.subheader("🔥 Grad-CAM Heatmap")
                gradcam_data = base64.b64decode(result["gradcam"])
                gradcam_img = Image.open(BytesIO(gradcam_data))

                # --- FIX #2 IS HERE ---
                st.image(gradcam_img, caption="Model Attention", use_container_width=True)

            except requests.exceptions.ConnectionError:
                st.error(f"⚠️ Connection Error: Could not connect to the API. Please ensure the backend server is running.")
            except requests.exceptions.Timeout:
                st.error("⚠️ Timeout Error: The server took too long to respond.")
            except requests.exceptions.HTTPError as err:
                st.error(f"⚠️ HTTP Error: The server returned an error: {err.response.status_code} {err.response.reason}")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")