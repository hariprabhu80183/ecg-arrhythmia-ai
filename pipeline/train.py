"""Train the beat classifier on MIT-BIH DS1, evaluate on unseen patients (DS2), export ONNX + demo data.

  python pipeline/train.py                 # downloads MIT-BIH from PhysioNet (~100 MB)
  python pipeline/train.py --synthetic     # offline smoke test with fake ECG
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn

from data import CLASSES, DEMO_RECORDS, DS1, DS2, VAL, demo_segment, extract_beats, load_record, synthetic_record
from model import BeatCNN

ROOT = Path(__file__).resolve().parent.parent
def load_split(records, data_dir, synthetic):
    recs = [synthetic_record(str(r), 300, seed=r) if synthetic else load_record(r, data_dir) for r in records]
    parts = [extract_beats(r) for r in recs]
    X = np.concatenate([p[0] for p in parts])
    R = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    return recs, X, R, y


def evaluate(model, X, R, y, bs=1024):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            logits, _ = model(torch.from_numpy(X[i : i + bs, None]), torch.from_numpy(R[i : i + bs]))
            preds.append(logits.argmax(1).numpy())
    return np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--data-dir", default=str(ROOT / ".mitdb"))
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    data_dir = Path(args.data_dir)

    if not args.synthetic:
        import wfdb

        data_dir.mkdir(exist_ok=True)
        if not (data_dir / "100.hea").exists():
            print("Downloading MIT-BIH from PhysioNet ...")
            wfdb.dl_database("mitdb", str(data_dir), records=[str(r) for r in DS1 + DS2])
    train_ids = [r for r in DS1 if r not in VAL] if not args.synthetic else DS1[:5]
    val_ids = VAL if not args.synthetic else DS1[5:7]
    _, X, R, y = load_split(train_ids, data_dir, args.synthetic)
    _, Xv, Rv, yv = load_split(val_ids, data_dir, args.synthetic)
    test_records, Xt, Rt, yt = load_split(DS2 if not args.synthetic else DS2[:4], data_dir, args.synthetic)
    print(f"train beats {len(y)}  {np.bincount(y, minlength=4)}   test beats {len(yt)}  {np.bincount(yt, minlength=4)}")

    # model selection on held-out DS1 *patients* (never touches DS2)
    tr = np.arange(len(y))
    model = BeatCNN(4, R[tr].mean(0), R[tr].std(0) + 1e-6)
    counts = np.bincount(y[tr], minlength=4).astype(np.float32)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.7, dtype=torch.float32)
    weights = weights / weights[0].item()
    weights[3] = min(float(weights[3]), 2.0)  # F is rare and patient-specific; don't let it dominate
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.epochs * (len(tr) // 256 + 1))

    Xtr, Rtr, ytr = torch.from_numpy(X[tr, None]), torch.from_numpy(R[tr]), torch.from_numpy(y[tr])
    curves, best_f1, best_state = [], -1, None
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 256):
            b = perm[i : i + 256]
            xb = Xtr[b]
            # augmentation: time-stretch, amplitude scale, baseline drift, small shift, gaussian noise
            if np.random.rand() < 0.5:
                s = float(np.random.uniform(0.88, 1.12))
                xb = torch.nn.functional.interpolate(xb, scale_factor=s, mode="linear", align_corners=False)
                L = xb.shape[-1]
                c0 = int(round(99 * s)) - 99
                xb = xb[..., c0 : c0 + 256] if L >= 256 + max(c0, 0) and c0 >= 0 else torch.nn.functional.pad(xb, (max(0, -c0), 0))[..., :256]
                if xb.shape[-1] < 256:
                    xb = torch.nn.functional.pad(xb, (0, 256 - xb.shape[-1]), mode="replicate")
            ph = torch.rand(len(b), 1, 1) * 6.28
            xb = xb + 0.3 * torch.sin(torch.linspace(0, 3.14, 256) * torch.rand(len(b), 1, 1) * 2 + ph)
            xb = xb * (1 + 0.15 * torch.randn(len(b), 1, 1))
            xb = torch.roll(xb, int(np.random.randint(-5, 6)), dims=-1)
            xb = xb + 0.05 * torch.randn_like(xb)
            logits, _ = model(xb, Rtr[b])
            loss = loss_fn(logits, ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        vp = evaluate(model, Xv, Rv, yv)
        vf1 = f1_score(yv, vp, average="macro", labels=[0, 1, 2, 3], zero_division=0)
        curves.append({"epoch": ep, "train_loss": round(total / len(tr), 4), "val_macro_f1": round(float(vf1), 4)})
        print(f"epoch {ep:2d}  loss {total / len(tr):.4f}  val macro-F1 {vf1:.4f}  ({time.time() - t0:.0f}s)")
        if vf1 > best_f1:
            best_f1, best_state = vf1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # ---- evaluation on unseen patients (DS2) ----
    pt = evaluate(model, Xt, Rt, yt)
    p, r, f, s = precision_recall_fscore_support(yt, pt, labels=[0, 1, 2, 3], zero_division=0)
    cm = confusion_matrix(yt, pt, labels=[0, 1, 2, 3])
    metrics = {
        "trained": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "synthetic": args.synthetic,
        "protocol": "inter-patient (de Chazal DS1 -> DS2), AAMI EC57 classes",
        "classes": CLASSES,
        "train_beats": int(len(tr)),
        "val_beats": int(len(yv)),
        "test_beats": int(len(yt)),
        "params": int(sum(x.numel() for x in model.parameters())),
        "accuracy": round(float((pt == yt).mean()), 4),
        "macro_f1": round(float(f.mean()), 4),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion": cm.tolist(),
        "curves": curves,
    }
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1", "per_class")}, indent=1))

    # ---- export ONNX ----
    model.eval()
    out = ROOT / "public" / "model" / "ecg_cnn.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (torch.zeros(1, 1, 256), torch.ones(1, 5)), str(out),
        input_names=["beat", "rr"], output_names=["logits", "cam"],
        dynamic_axes={"beat": {0: "n"}, "rr": {0: "n"}, "logits": {0: "n"}, "cam": {0: "n"}},
        opset_version=17, dynamo=False,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out))
    o_logits, _ = sess.run(None, {"beat": Xt[:64, None], "rr": Rt[:64]})
    with torch.no_grad():
        t_logits, _ = model(torch.from_numpy(Xt[:64, None]), torch.from_numpy(Rt[:64]))
    diff = float(np.abs(o_logits - t_logits.numpy()).max())
    print(f"ONNX export {out.stat().st_size / 1024:.0f} KB, max |torch - onnx| = {diff:.2e}")
    assert diff < 1e-3
    metrics["onnx_kb"] = round(out.stat().st_size / 1024)

    data_out = ROOT / "public" / "data"
    data_out.mkdir(parents=True, exist_ok=True)
    (data_out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    demos = [demo_segment(r) for r in test_records if r.name in DEMO_RECORDS or args.synthetic]
    order = list(DEMO_RECORDS)
    demos.sort(key=lambda d: order.index(d["name"]) if d["name"] in order else 99)
    (data_out / "records.json").write_text(json.dumps({"records": demos}, separators=(",", ":")))
    print(f"wrote {len(demos)} demo records")


if __name__ == "__main__":
    main()
