import os, glob, shutil
import streamlit as st, torch, numpy as np
from PIL import Image
from common import *

MODEL_PATH = "best_model.pt"
EXPECTED_MODEL_SIZE = 94_357_585
PART_PATHS = [f"best_model.pt.part{i:02d}" for i in range(5)]
join_error = None

# Reconstruct the model before checking for it or attempting to load it.
if not os.path.isfile(MODEL_PATH) or os.path.getsize(MODEL_PATH) != EXPECTED_MODEL_SIZE:
    missing_parts = [path for path in PART_PATHS if not os.path.isfile(path)]
    if missing_parts:
        join_error = "Missing model part file(s): " + ", ".join(missing_parts)
    else:
        temporary_path = MODEL_PATH + ".joining"
        try:
            with open(temporary_path, "wb") as out:
                for part_path in PART_PATHS:
                    with open(part_path, "rb") as part:
                        shutil.copyfileobj(part, out, length=1024 * 1024)
            joined_size = os.path.getsize(temporary_path)
            if joined_size != EXPECTED_MODEL_SIZE:
                raise ValueError(
                    f"Joined model size is {joined_size} bytes; "
                    f"expected {EXPECTED_MODEL_SIZE} bytes."
                )
            os.replace(temporary_path, MODEL_PATH)
            print(f"MODEL_JOIN_OK bytes={joined_size}", flush=True)
        except Exception as exc:
            join_error = f"Could not reconstruct {MODEL_PATH}: {exc}"
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
else:
    print(f"MODEL_JOIN_SKIPPED existing model bytes={os.path.getsize(MODEL_PATH)}", flush=True)

st.set_page_config(page_title="WBC Triage", page_icon="🩸")
st.title("🩸 WBC Morphology Triage")
st.caption("Upload ONE cropped white blood cell image. Output: Normal / Cancerous + Grad-CAM heat map.")

f = st.file_uploader("Cropped WBC image", type=["jpg", "jpeg", "png", "bmp", "tif"])
if not os.path.isfile(MODEL_PATH):
    st.error("The trained model file best_model.pt has not been added to this repository yet.")
    if join_error:
        st.error(join_error)
    st.stop()

@st.cache_resource
def load():
    ck = torch.load(MODEL_PATH, map_location="cpu")
    m = build_model(ck["arch"], False); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["arch"], ck["threshold"]

try:
    model, arch, thr = load()
    print(f"MODEL_LOAD_OK arch={arch}", flush=True)
except Exception as e:
    print(f"MODEL_LOAD_ERROR: {type(e).__name__}: {e}", flush=True)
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
