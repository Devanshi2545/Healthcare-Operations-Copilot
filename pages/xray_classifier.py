"""
X-Ray Classifier page: upload a chest X-ray -> NORMAL / PNEUMONIA + Grad-CAM heatmap.
Talks to the FastAPI backend (POST /xray/predict) through services.Backend.
"""

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

# pages/ is one level below the project root, so add the root to the import path.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import services  # noqa: E402

backend = services.get_backend()

st.markdown("## 🫁 Chest X-Ray Classifier")
st.write(
    "Upload a chest X-ray and the DenseNet121 model will classify it as **NORMAL** or **PNEUMONIA**. "
    "A Grad-CAM heatmap shows which regions influenced the prediction."
)
st.warning(
    "⚠️ Research / education prototype. **Not a medical device** - never use it for clinical decisions."
)

uploaded = st.file_uploader("Upload an X-ray image (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.info("Upload an image to get started.")
    st.stop()

image_bytes = uploaded.getvalue()
try:
    original = Image.open(io.BytesIO(image_bytes))
    original.load()
except Exception:
    st.error("That file could not be read as an image.")
    st.stop()

# Cache the result per uploaded file so reruns (e.g. sidebar changes) don't re-run the model.
file_key = f"{uploaded.name}:{len(image_bytes)}"
if st.session_state.get("xray_key") != file_key:
    st.session_state.pop("xray_result", None)
    st.session_state["xray_key"] = file_key

if st.button("🔬 Analyze X-Ray", type="primary"):
    with st.spinner("Running the model (the first request loads the network and can take a while)..."):
        try:
            st.session_state["xray_result"] = backend.xray_predict(
                image_bytes, uploaded.name, uploaded.type or "image/png"
            )
        except services.BackendError as err:
            st.session_state.pop("xray_result", None)
            st.error(f"Prediction failed: {err}")
        except Exception as err:  # network errors etc.
            st.session_state.pop("xray_result", None)
            st.error(f"Could not reach the prediction service: {err}")

result = st.session_state.get("xray_result")

col_img, col_cam = st.columns(2)
with col_img:
    st.markdown("##### Uploaded image")
    st.image(original, use_container_width=True)

if result:
    with col_cam:
        st.markdown("##### Grad-CAM heatmap")
        st.image(services.decode_png(result["gradcam_png_b64"]), use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    c1.metric("Predicted class", result["prediction"])
    c2.metric("Confidence", f"{result['confidence'] * 100:.1f}%")

    st.markdown("##### Class probabilities")
    probs = pd.DataFrame(
        {"Probability": result["probabilities"].values()}, index=list(result["probabilities"].keys())
    )
    st.bar_chart(probs)
    st.caption(result.get("disclaimer", ""))
else:
    with col_cam:
        st.markdown("##### Grad-CAM heatmap")
        st.caption("Click **Analyze X-Ray** to generate the prediction and heatmap.")
