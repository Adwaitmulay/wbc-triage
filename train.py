# WBC Cancer vs Normal - Colab training. Run: !python train.py
import os, re, json, glob, random, numpy as np, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
from common import *

DATA_DIR = os.environ.get("DATA_DIR", "/content/data")
EXTERNAL_DIR = os.environ.get("EXTERNAL_DIR", "")
OUT = os.environ.get("OUT_DIR", "outputs"); os.makedirs(OUT, exist_ok=True)
MODELS = ["resnet50", "efficientnet_b0", "densenet121"]
EPOCHS, BS, LR, SEED = 8, 32, 1e-4, 42
dev = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def label_of(p):
    s = p.lower().replace("\\", "/")
    if any(k in s for k in ["/hem", "normal", "_hem", "healthy"]): return 0
    if any(k in s for k in ["/all", "cancer", "_all", "leuk", "blast"]): return 1
    return None

def pid_of(p):
    n = os.path.basename(p)
    m = re.match(r"(UID_H?\\d+)", n)
    return m.group(1) if m else n.split("_")[0]

def collect(root):
    fs = [f for e in ("jpg", "jpeg", "png", "bmp", "tif") for f in glob.glob(f"{root}/**/*.{e}", recursive=True)]
    X, y, g = [], [], []
    for f in fs:
        l = label_of(f)
        if l is None: continue
        X.append(f); y.append(l); g.append(pid_of(f))
    return np.array(X), np.array(y), np.array(g)

class DS(Dataset):
    def __init__(s, X, y, tf): s.X, s.y, s.tf = X, y, tf
    def __len__(s): return len(s.X)
    def __getitem__(s, i): return s.tf(Image.open(s.X[i]).convert("RGB")), int(s.y[i])

X, y, g = collect(DATA_DIR)
print(f"images={len(X)} normal={(y==0).sum()} cancer={(y==1).sum()} patients={len(set(g))}")
assert len(X) > 0, "No images found - check DATA_DIR"
tv, te = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(X, y, g))
tr0, va0 = next(GroupShuffleSplit(1, test_size=0.15/0.85, random_state=SEED).split(X[tv], y[tv], g[tv]))
tr, va = tv[tr0], tv[va0]
assert not (set(g[tr]) & set(g[te])) and not (set(g[tr]) & set(g[va])) and not (set(g[va]) & set(g[te]))
mk = lambda idx, train: DataLoader(DS(X[idx], y[idx], get_tf(train)), batch_size=BS, shuffle=train, num_workers=2)
ltr, lva, lte = mk(tr, True), mk(va, False), mk(te, False)
w = torch.tensor(len(tr)/(2*np.bincount(y[tr], minlength=2)), dtype=torch.float32).to(dev)

@torch.no_grad()
def predict(m, loader):
    m.eval(); P, L = [], []
    for xb, yb in loader:
        with torch.autocast(dev, enabled=dev=="cuda"):
            P.append(torch.softmax(m(xb.to(dev)), 1)[:,1].float().cpu().numpy())
        L.append(yb.numpy())
    return np.concatenate(P), np.concatenate(L)

def metrics(p, l, thr):
    pr=(p>=thr).astype(int); tn,fp,fn,tp=confusion_matrix(l,pr,labels=[0,1]).ravel()
    return dict(auc=float(roc_auc_score(l,p)),sensitivity=float(tp/max(tp+fn,1)),specificity=float(tn/max(tn+fp,1)),accuracy=float((tp+tn)/len(l)),precision=float(tp/max(tp+fp,1)),tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn),threshold=float(thr))
def pick_thr(p,l,target=0.95):
    best=0.5
    for t in np.arange(0.05,0.96,0.01):
        if metrics(p,l,t)["sensitivity"]>=target: best=t
    return float(best)

results,best={},None
for name in MODELS:
    print(f"\\n===== {name} =====")
    m=build_model(name).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS); crit=nn.CrossEntropyLoss(weight=w)
    scaler=torch.cuda.amp.GradScaler(enabled=dev=="cuda"); bst,bauc=None,-1
    for ep in range(EPOCHS):
        m.train(); tl=0
        for xb,yb in ltr:
            xb,yb=xb.to(dev),yb.to(dev); opt.zero_grad()
            with torch.autocast(dev,enabled=dev=="cuda"): loss=crit(m(xb),yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl+=loss.item()
        sched.step(); pv,lv=predict(m,lva); auc=roc_auc_score(lv,pv)
        print(f"ep{ep+1} loss={tl/len(ltr):.4f} val_auc={auc:.4f}")
        if auc>bauc: bauc,bst=auc,{k:v.cpu().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(bst); pv,lv=predict(m,lva); thr=pick_thr(pv,lv); pt,lt=predict(m,lte)
    results[name]=dict(val_auc=float(bauc),test=metrics(pt,lt,thr),test_at_0_5=metrics(pt,lt,0.5))
    if EXTERNAL_DIR:
        Xe,ye,_=collect(EXTERNAL_DIR); pe,le=predict(m,DataLoader(DS(Xe,ye,get_tf(False)),batch_size=BS,num_workers=2))
        results[name]["external"]=metrics(pe,le,thr)
    print(json.dumps(results[name]["test"],indent=1))
    if best is None or bauc>best[1]: best=(name,bauc,bst,thr,pt,lt)

name,_,bst,thr,pt,lt=best
torch.save(dict(arch=name,state_dict=bst,threshold=thr,classes=CLASSES),f"{OUT}/best_model.pt")
json.dump(dict(best_model=name,results=results,split=dict(train=len(tr),val=len(va),test=len(te))),open(f"{OUT}/results.json","w"),indent=2)
cmx=confusion_matrix(lt,(pt>=thr).astype(int))
plt.figure(figsize=(4,4)); plt.imshow(cmx,cmap="Blues")
for i in range(2):
    for j in range(2): plt.text(j,i,cmx[i,j],ha="center",va="center")
plt.xticks([0,1],CLASSES); plt.yticks([0,1],CLASSES); plt.xlabel("Predicted"); plt.ylabel("True")
plt.title(f"{name} test"); plt.savefig(f"{OUT}/confusion_matrix.png",bbox_inches="tight"); plt.close()
m=build_model(name,False).to(dev); m.load_state_dict(bst); cam=GradCAM(m,target_layer(m,name))
idx=np.random.choice(te,8,replace=False); fig,ax=plt.subplots(2,8,figsize=(20,5))
for k,i in enumerate(idx):
    im=Image.open(X[i]).convert("RGB"); x=get_tf(False)(im).unsqueeze(0).to(dev); c,pr=cam(x,1)
    ax[0,k].imshow(im.resize((224,224))); ax[0,k].set_title(f"true={CLASSES[y[i]]}")
    ax[1,k].imshow(overlay(im,c)); ax[1,k].set_title(f"P(cancer)={pr[1]:.2f}")
    ax[0,k].axis("off"); ax[1,k].axis("off")
plt.savefig(f"{OUT}/gradcam_samples.png",bbox_inches="tight")
print("\\nDONE. Download outputs: best_model.pt, results.json, confusion_matrix.png, gradcam_samples.png")
