import streamlit as st, torch, numpy as np
from PIL import Image
import common, prep

st.set_page_config(page_title="WBC Triage", page_icon="🩸", layout="wide")
DISCLAIMER = ("Research prototype for triage support. Not a diagnosis. "
              "Trained on one leukemia type (ALL) only. Always confirm with a pathologist.")

@st.cache_resource
def load():
    ck = torch.load("best_model.pt", map_location="cpu")
    m = common.build_model(ck["arch"], False)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["arch"], float(ck["threshold"])

model, arch, THR = load()
tf = common.get_tf(False)

st.title("🩸 WBC Triage: Normal or Cancerous")
st.warning(DISCLAIMER)

if "step" not in st.session_state: st.session_state.step = 1
step = st.session_state.step
st.progress(step / 4, text=f"Step {step} of 4: " + ["Upload", "Prepared image", "Result", "Heat map"][step - 1])

def go(n):
    st.session_state.step = n; st.rerun()

if step == 1:
    st.write("Upload one cropped white blood cell image (jpg, png or bmp).")
    up = st.file_uploader("WBC image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        st.session_state.raw = Image.open(up).convert("RGB")
        st.image(st.session_state.raw, caption="Uploaded image", width=300)
        if st.button("Next"):
            try:
                st.session_state.prep = prep.prepare(st.session_state.raw)
            except Exception:
                st.error("Could not process this image. Please upload a cropped single WBC")
                st.stop()
            x = tf(st.session_state.prep).unsqueeze(0)
            cam_obj = common.GradCAM(model, common.target_layer(model, arch))
            cam, p = cam_obj(x, 1)
            st.session_state.cam, st.session_state.p = cam, float(p[1])
            go(2)
elif step == 2:
    c1, c2 = st.columns(2)
    c1.image(st.session_state.raw, caption="Uploaded", use_container_width=True)
    c2.image(st.session_state.prep, caption="Prepared input (background removed, cell centred)", use_container_width=True)
    a, b = st.columns(2)
    if a.button("Back"): go(1)
    if b.button("Next"): go(3)
elif step == 3:
    p = st.session_state.p; cancer = p >= THR
    (st.error if cancer else st.success)(f"**{'Cancerous' if cancer else 'Normal'}**")
    st.metric("P(cancer)", f"{p:.2f}")
    st.caption(f"Decision threshold used: {THR:.2f} (tuned for high sensitivity, so some normal cells are flagged for review).")
    a, b = st.columns(2)
    if a.button("Back"): go(2)
    if b.button("Next"): go(4)
else:
    c1, c2 = st.columns(2)
    c1.image(st.session_state.prep, caption="Prepared input", use_container_width=True)
    c2.image(common.overlay(st.session_state.prep, st.session_state.cam), caption="Grad-CAM heat map", use_container_width=True)
    st.caption("Red areas influenced the model's decision most.")
    if st.button("Analyse another image"):
        for k in ["raw", "prep", "cam", "p"]: st.session_state.pop(k, None)
        go(1)
