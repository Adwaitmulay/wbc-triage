import logging
import os
import shutil

import streamlit as st
import torch
from PIL import Image

from common import CLASSES, GradCAM, get_tf, load_model, overlay, target_layer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wbc-triage")

st.set_page_config(page_title="WBC Triage", page_icon="🩸")
st.title("🩸 WBC Morphology Triage")
st.caption("Upload ONE cropped white blood cell image. Output: Normal / Cancerous + Grad-CAM heat map.")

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
            join_error = f"Could not reconstruct {MODEL_PATH}: {type(exc).__name__}: {exc}"
            logger.exception("Model shard reconstruction failed")
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
else:
    print(f"MODEL_JOIN_SKIPPED existing model bytes={os.path.getsize(MODEL_PATH)}", flush=True)

if not os.path.isfile(MODEL_PATH):
    st.error("The trained model file best_model.pt is not available.")
    if join_error:
        st.error(join_error)
    st.stop()


@st.cache_resource
def load():
    model = load_model("best_model.pt")
    print(f"MODEL_LOAD_OK arch={model.wbc_arch}", flush=True)
    return model


try:
    model = load()
    arch = model.wbc_arch
    threshold = model.wbc_threshold
except Exception as exc:
    logger.exception("Model loading failed")
    print(f"MODEL_LOAD_ERROR: {type(exc).__name__}: {exc}", flush=True)
    st.error(f"best_model.pt failed to load: {type(exc).__name__}: {exc}")
    st.stop()

uploaded = st.file_uploader(
    "Cropped WBC image",
    type=["jpg", "jpeg", "png", "bmp", "tif"],
)

if uploaded is not None:
    try:
        with Image.open(uploaded) as opened:
            image = opened.convert("RGB")
        # Shrink the source image before creating tensors or running inference.
        image.thumbnail((224, 224), Image.Resampling.LANCZOS)
        tensor = get_tf(False)(image).unsqueeze(0)
        cam, probabilities = GradCAM(model, target_layer(model, arch))(tensor, 1)

        cancer_probability = float(probabilities[1])
        label = CLASSES[int(cancer_probability >= threshold)]
        left, right = st.columns(2)
        left.image(image, caption="Input", use_container_width=True)
        right.image(
            overlay(image, cam),
            caption="Grad-CAM (red = most influential)",
            use_container_width=True,
        )
        (st.error if label == "Cancerous" else st.success)(
            f"**{label}**  |  P(cancer) = {cancer_probability:.1%}"
        )
        st.caption(
            f"Model: {arch} | decision threshold: {threshold:.2f} "
            "(tuned for high sensitivity)"
        )
        print(
            f"PREDICTION_OK label={label} confidence={cancer_probability:.6f} "
            "heatmap=ok",
            flush=True,
        )
    except Exception as exc:
        logger.exception("Image prediction or Grad-CAM failed")
        print(f"PREDICTION_ERROR: {type(exc).__name__}: {exc}", flush=True)
        st.error(f"Could not process this image: {type(exc).__name__}: {exc}")

st.warning(
    "Research prototype for triage support only. Not a diagnosis; "
    "a pathologist must confirm."
)
