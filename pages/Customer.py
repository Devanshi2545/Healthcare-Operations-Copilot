"""
X-Ray Classifier — Streamlit Page
Converted from xray_colab.ipynb.
Upload a chest X-ray image → get NORMAL / PNEUMONIA prediction + Grad-CAM heatmap.

NOTE: st.set_page_config() is intentionally omitted — it is handled by main_app.py.
      Do NOT add it back here.

NOT a medical device. Research / education use only.
"""

import io
import sys
import os
from pathlib import Path

import streamlit as st
from PIL import Image
import numpy as np

# ── Make sure the BUILDATHON folder is on the path ───────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent  # pages/ → BUILDATHON/
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# ── Custom CSS (matches the main dashboard aesthetic) ────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .xray-hero {
        margin-bottom: 20px;
        padding-bottom: 14px;
        border-bottom: 1px solid #E2E8F0;
    }
    .xray-title {
        font-size: 1.9rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    .xray-subtitle {
        font-size: 0.95rem;
        color: #64748B;
        margin-top: 4px;
    }
    .result-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px 24px;
        margin-top: 16px;
    }
    .pred-label {
        font-size: 1.5rem;
        font-weight: 700;
    }
    .pred-normal   { color: #059669; }
    .pred-pneumonia { color: #DC2626; }
    .pred-other    { color: #0284C7; }
    .disclaimer {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 24px;
        border-top: 1px solid #E2E8F0;
        padding-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Page Header ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="xray-hero">
        <div class="xray-title">🫁 X-Ray Classifier</div>
        <div class="xray-subtitle">
            Upload a chest X-ray → AI predicts <strong>NORMAL</strong> vs <strong>PNEUMONIA</strong>
            with a Grad-CAM heatmap showing which regions influenced the decision.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar — model path ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🫁 X-Ray Classifier")
    model_path = st.text_input(
        "Model file path (.pt)",
        value=str(BASE_DIR / "xray_model.pt"),
        help="Path to the trained xray_model.pt file. Train it via the Colab notebook first.",
    )
    #st.caption("Train the model on Colab, then download `xray_model.pt` and place it in the BUILDATHON folder.")

# ── Main layout ───────────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("#### 📤 Upload X-Ray Image")
    uploaded = st.file_uploader(
        "Choose a chest X-ray (PNG / JPG / JPEG)",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded X-Ray", use_container_width=True)

with col_result:
    st.markdown("#### 🔬 Prediction & Grad-CAM")

    if not uploaded:
        st.info("👈 Upload an X-ray image on the left to get started.")
    else:
        model_file = Path(model_path)

        if not model_file.exists():
            st.error(
                f"**Model file not found:** `{model_path}`\n\n"
                "Please train the model on Google Colab using the provided notebook, "
                "then download `xray_model.pt` and place it in your BUILDATHON folder."
            )
            st.markdown(
                """
                **Quick steps:**
                1. Open `xray_colab.ipynb` in Google Colab
                2. Run all cells (Runtime → Run all)
                3. Download `xray_model.pt` from the Files panel
                4. Place it at the path shown in the sidebar
                """
            )
        else:
            # Try to import PyTorch — show helpful error if not installed
            try:
                import torch
                import torch.nn.functional as F
            except ImportError:
                st.error(
                    "**PyTorch is not installed.**\n\n"
                    "Run: `pip install torch torchvision scikit-learn matplotlib pillow`"
                )
                st.stop()

            try:
                from xray_model import predict_single
            except ImportError as e:
                st.error(f"Could not import xray_model: {e}")
                st.stop()

            with st.spinner("Running inference + Grad-CAM…"):
                try:
                    classes, probs, cam_img = predict_single(str(model_file), img)
                    top_idx = int(probs.argmax())
                    top_class = classes[top_idx]
                    top_prob = probs[top_idx]

                    # Pick colour based on prediction
                    if "NORMAL" in top_class.upper():
                        css_cls = "pred-normal"
                        icon = "✅"
                    elif "PNEUMONIA" in top_class.upper():
                        css_cls = "pred-pneumonia"
                        icon = "⚠️"
                    else:
                        css_cls = "pred-other"
                        icon = "🔵"

                    # Result box
                    st.markdown(
                        f"""
                        <div class="result-box">
                            <div class="pred-label {css_cls}">{icon} {top_class}</div>
                            <div style="margin-top:6px;color:#475569;">Confidence: <strong>{top_prob*100:.1f}%</strong></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # All class probabilities
                    st.markdown("**Class probabilities:**")
                    for cls, prob in sorted(zip(classes, probs), key=lambda t: -t[1]):
                        st.progress(float(prob), text=f"{cls}: {prob*100:.1f}%")

                    # Grad-CAM overlay
                    st.markdown("**Grad-CAM Heatmap** *(regions driving the prediction)*")
                    st.image(cam_img, use_container_width=True, caption="Grad-CAM Overlay")

                    # Download button for the heatmap
                    buf = io.BytesIO()
                    cam_img.save(buf, format="PNG")
                    st.download_button(
                        "⬇️ Download Grad-CAM image",
                        data=buf.getvalue(),
                        file_name="gradcam_overlay.png",
                        mime="image/png",
                    )

                except Exception as err:
                    st.error(f"Inference failed: {err}")
                    st.exception(err)

# ── Disclaimer ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="disclaimer">
        ⚠️ <strong>NOT a medical device.</strong>
        This tool is for research and education only. Outputs must not be used for
        clinical decisions without proper validation and regulatory approval.
    </div>
    """,
    unsafe_allow_html=True,
)
