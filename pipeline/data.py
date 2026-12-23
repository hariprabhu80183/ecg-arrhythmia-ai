"""MIT-BIH Arrhythmia Database loading, preprocessing and beat extraction.

Follows the standard inter-patient protocol (de Chazal et al., 2004):
  DS1 (train) and DS2 (test) contain different patients, so the test score
  measures how well the model generalises to people it has never seen.
Beats are grouped into AAMI EC57 classes: N, S, V, F (Q / paced records excluded).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import medfilt

FS = 360
PRE, POST = 99, 157  # samples around the R peak -> 256-sample window (0.71 s)
WIN = PRE + POST
CLASSES = ["N", "S", "V", "F"]
AAMI = {
    **dict.fromkeys(["N", "L", "R", "e", "j"], "N"),
    **dict.fromkeys(["A", "a", "J", "S"], "S"),
    **dict.fromkeys(["V", "E"], "V"),
    "F": "F",
}
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
VAL = [106, 116, 201, 223]  # held-out DS1 patients for model selection
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]


@dataclass
class Record:
    name: str
    signal: np.ndarray  # baseline-corrected MLII, mV
    peaks: np.ndarray  # R-peak sample indices (all annotated beats)
    symbols: list[str]  # original annotation symbols


def remove_baseline(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """Two cascaded median filters (200 ms, 600 ms) estimate baseline wander."""
    k1 = int(0.2 * fs) | 1
    k2 = int(0.6 * fs) | 1
    return x - medfilt(medfilt(x, k1), k2)


def load_record(rec: int, data_dir: Path) -> Record:
    import wfdb

    path = str(data_dir / str(rec))
    r = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    lead = r.sig_name.index("MLII") if "MLII" in r.sig_name else 0
    sig = remove_baseline(r.p_signal[:, lead].astype(np.float64))
    beat_syms = set(AAMI) | {"/", "f", "Q"}
    keep = [i for i, s in enumerate(ann.symbol) if s in beat_syms]
    return Record(str(rec), sig.astype(np.float32), np.asarray(ann.sample)[keep], [ann.symbol[i] for i in keep])


def rr_features(peaks: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """RR-interval features per beat.

    Returns (display [n, 4] in seconds: pre, post, local mean of previous 10, pre/local)
    and (model [n, 5]: pre, post and local divided by the patient's mean RR, pre/local, post/pre).
    Dividing by each patient's own mean RR removes the person-to-person heart-rate offset,
    the key trick for inter-patient generalisation (prematurity matters, not absolute RR).
    The browser demo ships these exact values, so training and inference match.
    """
    rr = np.diff(peaks) / fs
    n = len(peaks)
    pre = np.empty(n, np.float32)
    post = np.empty(n, np.float32)
    pre[1:] = rr
    pre[0] = rr[0] if len(rr) else 0.8
    post[:-1] = rr
    post[-1] = rr[-1] if len(rr) else 0.8
    local = np.empty(n, np.float32)
    for i in range(n):
        lo = max(1, i - 9)
        local[i] = pre[lo : i + 1].mean() if i >= 1 else pre[0]
    mean_rr = float(np.median(rr)) if len(rr) else 0.8
    display = np.stack([pre, post, local, pre / np.maximum(local, 1e-3)], 1).astype(np.float32)
    model = np.stack([pre / mean_rr, post / mean_rr, local / mean_rr, pre / np.maximum(local, 1e-3), post / np.maximum(pre, 1e-3)], 1)
    return display, np.clip(model, 0, 5).astype(np.float32)


def zscore(w: np.ndarray) -> np.ndarray:
    return ((w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-6)).astype(np.float32)


def extract_beats(rec: Record) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (windows [n, 256], rr [n, 4], labels [n]) for AAMI-labelled beats."""
    _, rr = rr_features(rec.peaks)
    X, R, y = [], [], []
    for i, (p, s) in enumerate(zip(rec.peaks, rec.symbols)):
        if s not in AAMI or p - PRE < 0 or p + POST > len(rec.signal):
            continue
        X.append(rec.signal[p - PRE : p + POST])
        R.append(rr[i])
        y.append(CLASSES.index(AAMI[s]))
    return zscore(np.asarray(X)), np.asarray(R), np.asarray(y, np.int64)


def synthetic_record(name: str, seconds: int = 300, seed: int = 0) -> Record:
    """Fake ECG with N/S/V/F-like morphology for offline tests (no PhysioNet access)."""
    rng = np.random.default_rng(seed)
    t_beat = np.arange(-PRE, POST) / FS
    shapes = {
        "N": lambda: 1.0 * np.exp(-(t_beat / 0.012) ** 2) + 0.15 * np.exp(-((t_beat + 0.18) / 0.03) ** 2) + 0.3 * np.exp(-((t_beat - 0.25) / 0.05) ** 2),
        "A": lambda: 0.9 * np.exp(-(t_beat / 0.012) ** 2) + 0.3 * np.exp(-((t_beat - 0.22) / 0.05) ** 2),
        "V": lambda: 1.4 * np.exp(-(t_beat / 0.04) ** 2) - 0.6 * np.exp(-((t_beat - 0.15) / 0.07) ** 2),
        "F": lambda: 1.2 * np.exp(-(t_beat / 0.025) ** 2) - 0.3 * np.exp(-((t_beat - 0.2) / 0.06) ** 2),
    }
    n = seconds * FS
    sig = 0.02 * rng.standard_normal(n)
    peaks, syms, pos = [], [], int(0.5 * FS)
    while pos + POST < n:
        s = rng.choice(["N", "A", "V", "F"], p=[0.8, 0.08, 0.08, 0.04])
        rr = 0.8 * (0.7 if s in "AV" else 1.0) + 0.05 * rng.standard_normal()
        pos += int(rr * FS)
        if pos + POST >= n:
            break
        sig[pos - PRE : pos + POST] += shapes[s]()
        peaks.append(pos)
        syms.append(s)
    return Record(name, sig.astype(np.float32), np.asarray(peaks), syms)


DEMO_RECORDS = {
    "100": "Mostly normal sinus rhythm, a few atrial premature beats",
    "200": "Frequent ventricular ectopy (PVCs, bigeminy)",
    "213": "Fusion beats (F) mixed with PVCs",
    "232": "Sinus bradycardia with many atrial premature beats",
    "233": "Multiform PVCs, couplets and fusion beats",
    "221": "Atrial fibrillation with PVCs",
    "222": "Junctional and atrial ectopy, paroxysmal flutter",
    "105": "Very noisy recording - a robustness test",
}

def demo_segment(rec, seconds=60):
    """Pick the 60 s window with the most non-normal beats, for the browser demo."""
    n = seconds * FS
    best, best_score = 0, -1
    labels = [AAMI.get(s, "Q") for s in rec.symbols]
    for start in range(0, max(1, len(rec.signal) - n), 10 * FS):
        sel = [(p, l) for p, l in zip(rec.peaks, labels) if start + 100 <= p < start + n - 160]
        kinds = {l for _, l in sel}
        score = len(kinds) * 1000 + sum(l != "N" for _, l in sel)
        if score > best_score:
            best, best_score = start, score
    rr, feats = rr_features(rec.peaks)
    keep = [i for i, p in enumerate(rec.peaks) if best + 100 <= p < best + n - 160]
    return {
        "name": rec.name,
        "description": DEMO_RECORDS.get(rec.name, ""),
        "fs": FS,
        "start_s": round(best / FS, 1),
        "scale": 1000,
        "signal": np.round(rec.signal[best : best + n] * 1000).astype(int).tolist(),
        "beats": [
            {"i": int(rec.peaks[k] - best), "label": labels[k], "rr": [round(float(v), 4) for v in rr[k]],
             "f": [round(float(v), 5) for v in feats[k]]}
            for k in keep
        ],
    }
