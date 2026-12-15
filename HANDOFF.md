# HANDOFF - WBC Triage

## Task
One cropped WBC image -> Normal / Cancerous + Grad-CAM heat map, based on WBC morphology only. Planned integration with HemaNexus later.

## Decisions
- Binary only: Normal vs Cancerous (not ALL/AML/CLL subtyping).
- Streamlit demo first; HemaNexus integration later.
- Patient-level split to avoid leakage; sensitivity prioritized, with validation threshold tuned for >=95% sensitivity.

## Files
app.py, common.py, train.py, requirements.txt, best_model.pt.

## Dataset scope
C-NMC 2019 is the main dataset (ALL vs normal). Optional external evaluation: Raabin-Leukemia / ALL-IDB. PBC may broaden normal WBC types. C-NMC alone supports claims only about ALL vs normal, not all cancers.

## Deployment
requirements.txt selects CPU-only PyTorch wheels. runtime.txt pins Python 3.11.9. Render's free 512 MB tier may not have enough RAM to load a CNN; Hugging Face Spaces or Streamlit Community Cloud are alternatives.

## Shift 2: 4-step wizard (app.py, quality.py)
Step 1 case + CBC, Step 2 up to 5 images, Step 3 quality check (size, sharpness, shape; heuristic thresholds in quality.py), Step 4 per-image Normal/Cancerous + Grad-CAM and case summary.
Model loads lazily on step 4. Not built: step 5 (ranked patterns, PDF), WBC type model, login/database.
