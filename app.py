import datetime
import gc
import io
import logging
import os
import random
import shutil

import streamlit as st
from PIL import Image

import quality

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wbc-triage")

st.set_page_config(page_title="Hematologic Malignancy Triage", page_icon="🩸")

MODEL_PATH = "best_model.pt"
EXPECTED_MODEL_SIZE = 94_357_585
PART_PATHS = [f"best_model.pt.part{i:02d}" for i in range(5)]
MAX_IMAGES = 5                 # keeps Render's 512 MB safe
MAX_FILE_BYTES = 15 * 1024 * 1024
STEPS = ["Case & CBC", "Images", "Quality check", "Triage"]

# ---------------------------------------------------------------- model file
join_error = None
if not os.path.isfile(MODEL_PATH) or os.path.getsize(MODEL_PATH) != EXPECTED_MODEL_SIZE:
    missing = [p for p in PART_PATHS if not os.path.isfile(p)]
    if missing:
        join_error = "Missing model part file(s): " + ", ".join(missing)
    else:
        tmp = MODEL_PATH + ".joining"
        try:
            with open(tmp, "wb") as out:
                for p in PART_PATHS:
                    with open(p, "rb") as part:
                        shutil.copyfileobj(part, out, length=1024 * 1024)
            size = os.path.getsize(tmp)
            if size != EXPECTED_MODEL_SIZE:
                raise ValueError(f"Joined model is {size} bytes; expected {EXPECTED_MODEL_SIZE}.")
            os.replace(tmp, MODEL_PATH)
            print(f"MODEL_JOIN_OK bytes={size}", flush=True)
        except Exception as exc:
            join_error = f"Could not reconstruct {MODEL_PATH}: {type(exc).__name__}: {exc}"
            logger.exception("Model shard reconstruction failed")
            if os.path.exists(tmp):
                os.remove(tmp)
else:
    print(f"MODEL_JOIN_SKIPPED existing model bytes={os.path.getsize(MODEL_PATH)}", flush=True)


@st.cache_resource
def load():
    # Imported here so steps 1-3 stay light; torch is only loaded when triage runs.
    from common import load_model
    model = load_model(MODEL_PATH)
    print(f"MODEL_LOAD_OK arch={model.wbc_arch}", flush=True)
    return model


# -------------------------------------------------------------- session state
S = st.session_state


def new_case_id():
    return f"HM-{datetime.date.today().year}-{random.randint(10000, 99999)}"


def reset_case():
    S.step = 1
    S.case = {"case_id": new_case_id()}
    S.images = []
    S.results = None
    S.notice = None


if "step" not in S:
    reset_case()


def go(n):
    S.step = n


def start_triage():
    S.results = None          # inclusion may have changed, so always recompute
    S.step = 4


# ------------------------------------------------------------------- helpers
def process_uploads(files):
    """Decode, size-check and quality-check each upload. Keeps only a <=224px copy."""
    records = []
    for f in files[:MAX_IMAGES]:
        rec = {"name": f.name, "status": "fail", "msgs": [], "score": None,
               "size": None, "thumb": None, "include": False}
        try:
            data = f.getvalue()
            if len(data) > MAX_FILE_BYTES:
                rec["msgs"] = [f"File is larger than {MAX_FILE_BYTES // 1024 // 1024} MB."]
            else:
                with Image.open(io.BytesIO(data)) as opened:
                    w, h = opened.size
                    if w * h > quality.MAX_PIXELS:
                        rec["msgs"] = [f"Image is too large ({w}x{h}px)."]
                    else:
                        img = opened.convert("RGB")
                        rec["size"] = (w, h)
                        status, msgs, score = quality.analyse(img, (w, h))
                        rec.update(status=status, msgs=msgs, score=score)
                        if status != "fail":
                            thumb = img.copy()
                            thumb.thumbnail((224, 224), Image.Resampling.LANCZOS)
                            rec["thumb"] = thumb
                            rec["include"] = True
                        else:
                            rec["thumb"] = None
                        del img
        except Exception as exc:
            logger.exception("Could not read %s", f.name)
            rec["msgs"] = [f"Could not read image ({type(exc).__name__})."]
        records.append(rec)
        gc.collect()
    return records


def run_triage(model, records):
    from common import CLASSES, GradCAM, get_tf, overlay, target_layer
    arch, threshold = model.wbc_arch, model.wbc_threshold
    cam_engine = GradCAM(model, target_layer(model, arch))
    results = []
    progress = st.progress(0.0, text="Running triage...")
    for i, rec in enumerate(records):
        out = {"name": rec["name"], "thumb": rec["thumb"], "status": rec["status"],
               "msgs": rec["msgs"], "error": None}
        tensor = None
        try:
            tensor = get_tf(False)(rec["thumb"]).unsqueeze(0)
            cam, probs = cam_engine(tensor, 1)
            p = float(probs[1])
            out.update(prob=p, label=CLASSES[int(p >= threshold)], heat=overlay(rec["thumb"], cam))
            print(f"PREDICTION_OK name={rec['name']} label={out['label']} p={p:.6f}", flush=True)
        except Exception as exc:
            logger.exception("Triage failed for %s", rec["name"])
            print(f"PREDICTION_ERROR: {type(exc).__name__}: {exc}", flush=True)
            out["error"] = f"{type(exc).__name__}: {exc}"
        results.append(out)
        del tensor
        gc.collect()
        progress.progress((i + 1) / len(records), text=f"Processed {i + 1} of {len(records)}")
    progress.empty()
    return {"items": results, "arch": arch, "threshold": threshold}


def stepper():
    cols = st.columns(len(STEPS))
    for i, (col, name) in enumerate(zip(cols, STEPS), start=1):
        if i == S.step:
            col.markdown(f"**:red[{i}. {name}]**")
        elif i < S.step:
            col.markdown(f"✓ {i}. {name}")
        else:
            col.markdown(f":gray[{i}. {name}]")
    st.divider()


# ----------------------------------------------------------------------- page
st.title("🩸 Hematologic Malignancy Triage")
st.caption("AI-assisted triage for hematologic malignancies from peripheral blood WBC morphology")
stepper()

if S.get("notice"):
    st.warning(S.notice)
    S.notice = None

# ---- Step 1: case + CBC -------------------------------------------------------
if S.step == 1:
    st.subheader("Case & CBC details")
    c = S.case
    with st.form("case_form"):
        case_id = st.text_input("Case ID", value=c.get("case_id", new_case_id()))
        patient = st.text_input("Patient ID / name (optional)", value=c.get("patient", ""),
                                help="Public demo: use an anonymous ID, not a real name.")
        a, b = st.columns(2)
        age = a.number_input("Age (years)", min_value=0, max_value=120, step=1,
                             value=int(c.get("age", 0)))
        sexes = ["Select…", "Female", "Male", "Other"]
        sex = b.selectbox("Sex", sexes, index=sexes.index(c.get("sex", "Select…")))
        st.markdown("**CBC (optional)**")
        d, e = st.columns(2)
        wbc = d.number_input("WBC count (×10⁹/L)", min_value=0.0, max_value=1000.0,
                             value=c.get("wbc"), placeholder="e.g. 8.5")
        hb = e.number_input("Hemoglobin (g/dL)", min_value=0.0, max_value=25.0,
                            value=c.get("hb"), placeholder="e.g. 13.5")
        f_, g = st.columns(2)
        plt = f_.number_input("Platelets (×10⁹/L)", min_value=0.0, max_value=3000.0,
                              value=c.get("plt"), placeholder="e.g. 250")
        blasts = g.number_input("Blasts (%)", min_value=0.0, max_value=100.0,
                                value=c.get("blasts"), placeholder="e.g. 0")
        submitted = st.form_submit_button("Save & Continue", type="primary")
    if submitted:
        problems = []
        if not case_id.strip():
            problems.append("Case ID is required.")
        if age < 1:
            problems.append("Enter the patient's age.")
        if sex == "Select…":
            problems.append("Select the sex.")
        if problems:
            for p in problems:
                st.error(p)
        else:
            S.case = {"case_id": case_id.strip(), "patient": patient.strip(), "age": int(age),
                      "sex": sex, "wbc": wbc, "hb": hb, "plt": plt, "blasts": blasts}
            go(2)
            st.rerun()

# ---- Step 2: images ----------------------------------------------------------
elif S.step == 2:
    st.subheader("Peripheral smear images")
    st.write(f"Upload up to {MAX_IMAGES} **cropped single white blood cell** images for this case.")
    files = st.file_uploader("Cell images", type=["jpg", "jpeg", "png", "bmp", "tif"],
                             accept_multiple_files=True)
    if files and len(files) > MAX_IMAGES:
        st.warning(f"Only the first {MAX_IMAGES} images will be used.")
    left, right = st.columns(2)
    left.button("← Back", on_click=go, args=(1,))
    if right.button("Run quality check →", type="primary", disabled=not files):
        S.images = process_uploads(files)
        S.results = None
        go(3)
        st.rerun()

# ---- Step 3: quality check ---------------------------------------------------
elif S.step == 3:
    st.subheader("Morphology quality check")
    if not S.images:
        st.info("No images yet. Go back and upload some.")
    for i, rec in enumerate(S.images):
        col_img, col_info = st.columns([1, 3])
        if rec["thumb"] is not None:
            col_img.image(rec["thumb"], width=110)
        with col_info:
            st.markdown(f"**{rec['name']}**" + (f"  ·  {rec['size'][0]}×{rec['size'][1]} px" if rec["size"] else ""))
            if rec["status"] == "pass":
                st.success("Pass")
            elif rec["status"] == "warn":
                st.warning("Warning: " + " ".join(rec["msgs"]))
            else:
                st.error("Rejected: " + " ".join(rec["msgs"]))
            if rec["status"] != "fail":
                rec["include"] = st.checkbox("Include in triage", value=rec["include"], key=f"inc_{i}_{rec['name']}")
        st.divider()
    usable = [r for r in S.images if r["include"]]
    st.caption("Checks are simple heuristics (size, sharpness, shape). A warning does not block triage; "
               "a rejected image is excluded.")
    left, right = st.columns(2)
    left.button("← Back", on_click=go, args=(2,))
    right.button("Run triage →", type="primary", disabled=not usable, on_click=start_triage)

# ---- Step 4: triage ----------------------------------------------------------
elif S.step == 4:
    st.subheader("Triage results")
    if join_error and not os.path.isfile(MODEL_PATH):
        st.error("The trained model file is not available. " + join_error)
        st.stop()

    if S.results is None:
        usable = [r for r in S.images if r["include"]]
        try:
            with st.spinner("Loading model (first run can take a minute)..."):
                model = load()
            S.results = run_triage(model, usable)
        except Exception as exc:
            logger.exception("Triage run failed")
            print(f"MODEL_LOAD_ERROR: {type(exc).__name__}: {exc}", flush=True)
            st.error(f"Triage could not run: {type(exc).__name__}: {exc}")
            st.button("← Back", on_click=go, args=(3,))
            st.stop()

    res = S.results
    items = res["items"]
    ok = [x for x in items if not x["error"]]
    flagged = [x for x in ok if x["label"] == "Cancerous"]
    c = S.case

    st.markdown(f"**Case {c.get('case_id', '-')}**" + (f"  ·  {c['patient']}" if c.get("patient") else "")
                + f"  ·  {c.get('age', '?')} y, {c.get('sex', '?')}")
    cbc = [f"{lab}: {c[k]:g}" for lab, k in [("WBC", "wbc"), ("Hb", "hb"), ("Platelets", "plt"), ("Blasts %", "blasts")]
           if c.get(k) is not None]
    if cbc:
        st.caption("CBC (recorded, not used by the model): " + "  |  ".join(cbc))

    if not ok:
        st.error("No image could be processed. See the errors below.")
    elif flagged:
        top = max(x["prob"] for x in flagged)
        st.error(f"**{len(flagged)} of {len(ok)} images flagged Cancerous** (highest P(cancer) {top:.1%}). "
                 "Pathologist review recommended.")
    else:
        st.success(f"**No image flagged Cancerous** ({len(ok)} analysed). "
                   "A normal result on a few cells does not rule out malignancy.")
    if any(x["status"] == "warn" for x in ok):
        st.warning("Some analysed images had quality warnings. Interpret those results with care.")

    for x in items:
        st.markdown(f"#### {x['name']}")
        if x["error"]:
            st.error(f"Could not process this image: {x['error']}")
            continue
        a, b = st.columns(2)
        a.image(x["thumb"], caption="Input", width=300)
        b.image(x["heat"], caption="Grad-CAM (red = most influential)", width=300)
        (st.error if x["label"] == "Cancerous" else st.success)(
            f"**{x['label']}**  |  P(cancer) = {x['prob']:.1%}")
        if x["status"] == "warn":
            st.caption("Quality warning: " + " ".join(x["msgs"]))
    st.caption(f"Model: {res['arch']} | decision threshold: {res['threshold']:.2f} (tuned for high sensitivity)")

    left, right = st.columns(2)
    left.button("← Back", on_click=go, args=(3,))
    right.button("New case", on_click=reset_case)

st.warning("Research prototype for triage support only. Not a diagnosis; a pathologist must confirm.")
