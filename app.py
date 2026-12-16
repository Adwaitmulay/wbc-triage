import gc
import numpy as np, streamlit as st, torch
from PIL import Image
import common, prep

torch.set_num_threads(1)
st.set_page_config(page_title="WBC Triage", page_icon="🩸", layout="wide")
DISCLAIMER = ("Research prototype for triage support. Not a diagnosis. "
              "Trained on one leukemia type (ALL) only. Always confirm with a pathologist.")

@st.cache_resource
def load():
    try:
        ck = torch.load("best_model.pt", map_location="cpu", mmap=True)
    except Exception:
        ck = torch.load("best_model.pt", map_location="cpu")
    arch, thr = ck["arch"], float(ck["threshold"])
    m = common.build_model(arch, False)
    m.load_state_dict(ck["state_dict"]); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    del ck; gc.collect()
    return m, arch, thr

model, ARCH, THR = load()
tf = common.get_tf(False)

def predict_with_cam(x):
    """Same result as common.GradCAM (layer4 output, class 1) but low memory:
    the heavy layers run without gradients; backward only goes through avgpool+fc."""
    m = model
    with torch.no_grad():
        h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        a = m.layer4(m.layer3(m.layer2(m.layer1(h))))
    a = a.detach().requires_grad_(True)
    with torch.enable_grad():
        out = m.fc(torch.flatten(m.avgpool(a), 1))
        out[:, 1].sum().backward()
    w = a.grad.mean((2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(1, keepdim=True)).detach()
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    p = torch.softmax(out.detach(), 1)[0].cpu().numpy()
    return cam, float(p[1])

st.title("🩸 WBC Triage: Normal or Cancerous")
st.warning(DISCLAIMER)

with st.expander("Model performance (held-out test patients, C-NMC 2019)"):
    st.markdown(
        "| Metric | Value |\n|---|---|\n"
        "| Sensitivity (cancers caught) | **96.4%** (798 of 828) |\n"
        "| Accuracy | **82.9%** |\n"
        "| Specificity (normals cleared) | 66.8% |\n"
        "| AUC | 0.909 |\n"
    )
    st.caption("Fixed results from the test set, not a score for the uploaded image. "
               "Test patients were never used in training. About 1 in 3 normal cells is flagged for review "
               "because the threshold favours catching cancers. Cancer cells come from one leukemia type (ALL) only.")

if "step" not in st.session_state: st.session_state.step = 1
step = st.session_state.step
st.progress(step / 4, text=f"Step {step} of 4: " + ["Upload", "Prepared image", "Result", "Heat map"][step - 1])

def go(n):
    st.session_state.step = n; st.rerun()

if step == 1:
    st.write("Upload one cropped white blood cell image (jpg, png or bmp).")
    up = st.file_uploader("WBC image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        try:
            raw = Image.open(up).convert("RGB")
            raw.thumbnail((1200, 1200))
        except Exception:
            st.error("Could not read this file. Please upload a valid jpg, png or bmp image of a cropped single WBC.")
            st.stop()
        st.image(raw, caption="Uploaded image", width=300)
        if st.button("Next"):
            try:
                pre = prep.prepare(raw)
                cam, p = predict_with_cam(tf(pre).unsqueeze(0))
            except Exception:
                st.error("Could not process this image. Please upload a cropped single WBC")
                st.stop()
            st.session_state.update(raw=raw, prep=pre, cam=cam, p=p)
            gc.collect(); go(2)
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
