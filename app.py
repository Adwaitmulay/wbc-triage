import os, glob
import streamlit as st, torch, numpy as np
from PIL import Image
from common import *

if not os.path.exists("best_model.pt"):
    parts = sorted(glob.glob("best_model.pt.part*"))
    if parts:
        with open("best_model.pt", "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    out.write(f.read())

st.set_page_config(page_title="WBC Triage", page_icon="🩸")
st.title("🩸 WBC Morphology Triage")
st.caption("Upload ONE cropped white blood cell image. Output: Normal / Cancerous + Grad-CAM heat map.")

f = st.file_uploader("Cropped WBC image", type=["jpg", "jpeg", "png", "bmp", "tif"])
if not os.path.exists("best_model.pt"):
    st.error("The trained model file best_model.pt has not been added to this repository yet.")
    st.stop()

@st.cache_resource
def load():
    ck = torch.load("best_model.pt", map_location="cpu")
    m = build_model(ck["arch"], False); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["arch"], ck["threshold"]

try:
    model, arch, thr = load()
except Exception as e:
    st.error(f"best_model.pt failed to load: {e}"); st.stop()

if f:
    try:
        img = Image.open(f).convert("RGB")
        x = get_tf(False)(img).unsqueeze(0)
        cam, p = GradCAM(model, target_layer(model, arch))(x, 1)
        label = CLASSES[int(p[1] >= thr)]
        c1, c2 = st.columns(2)
        c1.image(img, caption="Input", use_container_width=True)
        c2.image(overlay(img, cam), caption="Grad-CAM (red = most influential)", use_container_width=True)
        (st.error if label == "Cancerous" else st.success)(f"**{label}**  |  P(cancer) = {p[1]:.1%}")
        st.caption(f"Model: {arch} | decision threshold: {thr:.2f} (tuned for high sensitivity)")
    except Exception as e:
        st.error(f"Could not process this image: {e}")
st.warning("Research prototype for triage support only. Not a diagnosis; a pathologist must confirm.")
