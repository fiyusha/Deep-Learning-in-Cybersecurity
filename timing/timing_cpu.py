"""Final timing of Logistic Regression, HGB and the MLP in one CPU-only Kaggle session (4 cores).
Run as one cell in a notebook with the dataset dlc-a1-data attached and Accelerator = None."""
import glob, os, sys, json, time, platform
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

cfg = glob.glob("/kaggle/input/**/config.json", recursive=True)[0]
D = os.path.dirname(cfg); sys.path.insert(0, D)
import common

assert not torch.cuda.is_available(), "Turn the accelerator OFF (Accelerator = None)"
torch.set_num_threads(os.cpu_count())
print("CPU cores:", os.cpu_count(), "| torch", torch.__version__, "| python", platform.python_version())

parts = ["train", "val", "test"]
X = {p: pd.read_parquet(f"{D}/X_{p}.parquet").values.astype("float32") for p in parts}
y = {p: np.load(f"{D}/y_{p}.npy").astype("float32") for p in parts}


class Block(nn.Module):
    def __init__(s, w, p):
        super().__init__()
        s.f = nn.Sequential(nn.BatchNorm1d(w), nn.GELU(), nn.Dropout(p), nn.Linear(w, w))
    def forward(s, x): return x + s.f(x)


class MLP(nn.Module):
    def __init__(s, d_in=59, w=256, p=0.2):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(d_in, w), nn.BatchNorm1d(w), nn.GELU(), nn.Dropout(p))
        s.blocks = nn.Sequential(Block(w, p), Block(w, p))
        s.out = nn.Linear(w, 1)
    def forward(s, x): return s.out(s.blocks(s.inp(x))).squeeze(1)


def predict(model, Xnp, bs=20000):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xnp), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(Xnp[i:i+bs]))).numpy())
    return np.concatenate(out)


def train_mlp(seed, lr=1e-3, wd=1e-4, bs=2048, max_ep=40, patience=6):
    common.set_seed(seed); torch.manual_seed(seed)
    m = MLP(); print("params:", sum(p.numel() for p in m.parameters() if p.requires_grad))
    pw = float((y["train"] == 0).sum() / (y["train"] == 1).sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)
    Xt, yt = torch.from_numpy(X["train"]), torch.from_numpy(y["train"])
    g = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, bad = -1, 0, None, 0
    t0 = time.perf_counter()
    for ep in range(max_ep):
        m.train(); perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i+bs]
            if len(idx) < 2: continue
            opt.zero_grad(); lossf(m(Xt[idx]), yt[idx]).backward(); opt.step()
        sch.step()
        ap = average_precision_score(y["val"], predict(m, X["val"]))
        if ap > best:
            best, best_ep, bad = ap, ep + 1, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    t = time.perf_counter() - t0
    m.load_state_dict(best_state)
    print(f"seed {seed}: stopped at epoch {ep+1}, best epoch {best_ep}, val PR-AUC {best:.4f}, train {t:.1f} s")
    return m, t, best_ep


res = {"cpu_cores": os.cpu_count(), "mlp": {}}
tr, inf = [], []
for s in common.SEEDS:
    m, t, be = train_mlp(s)
    xb = X["test"][:1000]; times = []
    for _ in range(20):
        t0 = time.perf_counter(); predict(m, xb); times.append((time.perf_counter() - t0) * 1000)
    p = predict(m, X["test"])
    print("  test PR-AUC:", round(average_precision_score(y["test"], p), 4), "| infer ms/1000:", round(float(np.median(times)), 2))
    res["mlp"][s] = dict(train_s=t, infer_ms=float(np.median(times)), best_epoch=be)
    tr.append(t); inf.append(float(np.median(times)))
res["mlp_train_mean"], res["mlp_train_std"], res["mlp_infer_mean"] = float(np.mean(tr)), float(np.std(tr, ddof=1)), float(np.mean(inf))

t0 = time.perf_counter()
lr_m = LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(X["train"], y["train"])
res["logreg_train_s"] = time.perf_counter() - t0
t0 = time.perf_counter()
hgb = HistGradientBoostingClassifier(max_depth=None, learning_rate=0.1, min_samples_leaf=20, max_iter=200,
        early_stopping=False, class_weight="balanced", random_state=42).fit(X["train"], y["train"])
res["hgb_train_s"] = time.perf_counter() - t0
for name, mod in [("logreg", lr_m), ("hgb", hgb)]:
    xb = X["test"][:1000]; ts = []
    for _ in range(20):
        t0 = time.perf_counter(); mod.predict_proba(xb); ts.append((time.perf_counter() - t0) * 1000)
    res[f"{name}_infer_ms"] = float(np.median(ts))

print(json.dumps(res, indent=2))
json.dump(res, open("/kaggle/working/timing_cpu_all.json", "w"), indent=2)
