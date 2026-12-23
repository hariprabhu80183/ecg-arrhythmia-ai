<div align="center">

# 🫀 ECG Arrhythmia AI

**Beat-by-beat arrhythmia detection on real ECGs, running in your browser, with an explanation for every prediction.**

### [▶ Live demo](https://ecg-arrhythmia-ai.vercel.app)

[![CI](https://github.com/hariprabhu80183/ecg-arrhythmia-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hariprabhu80183/ecg-arrhythmia-ai/actions/workflows/ci.yml)
[![Train](https://github.com/hariprabhu80183/ecg-arrhythmia-ai/actions/workflows/train.yml/badge.svg)](https://github.com/hariprabhu80183/ecg-arrhythmia-ai/actions/workflows/train.yml)
![PyTorch](https://img.shields.io/badge/PyTorch-1D--CNN-ee4c2c?logo=pytorch&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web%20(WASM)-005ced?logo=onnx&logoColor=white)
![Dataset](https://img.shields.io/badge/data-MIT--BIH%20Arrhythmia-3fb950)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/screenshot.png" alt="ECG Arrhythmia AI" width="100%">

</div>

---

## What it does

- Plays **real MIT-BIH recordings** on an ICU-style monitor and classifies **every heartbeat** in the browser
  as **N**ormal, **S**upraventricular ectopic, **V**entricular ectopic or **F**usion (AAMI EC57 classes)
- Shows the model's prediction **next to the cardiologists' annotation** for each beat, so you can see where they disagree
- Explains each prediction with a **Class Activation Map (CAM)**: which part of the waveform drove the decision
- Shows the **RR-interval evidence** (prematurity, compensatory pause) that separates ectopic from normal beats
- Includes a **model card** with per-class precision, recall and F1, a confusion matrix and training curves

No server and no uploads. The 1D-CNN (~58k parameters, 229 KB) runs locally through **ONNX Runtime Web (WebAssembly)**.

## 📊 Results: evaluated on patients the model has never seen

Most ECG papers split beats **randomly**, so the same patient appears in both train and test, and they report 98–99% accuracy.
This project uses the stricter **inter-patient protocol** (de Chazal et al., 2004): 22 patients for training (DS1),
**22 different patients** for testing (DS2). That is what a model deployed on a new patient actually faces.

| Class | Precision | Recall | F1 | Test beats |
|---|---:|---:|---:|---:|
| **N** · Normal | 0.956 | 0.919 | 0.937 | 44,239 |
| **S** · Supraventricular ectopic | 0.151 | 0.158 | 0.155 | 1,837 |
| **V** · Ventricular ectopic | 0.638 | 0.958 | 0.766 | 3,220 |
| **F** · Fusion | 0.002 | 0.003 | 0.003 | 388 |
| **Overall** | | | **macro-F1 0.465** | **accuracy 88.6%** |

**Reading these numbers honestly:**
- **Ventricular ectopic beats (PVCs) are caught with 95.8% recall on new patients, and normal beats reach F1 0.937. PVCs are the clinically important arrhythmia that a Holter screen exists to catch.**
- **S beats are the hardest class.** They look almost identical to normal beats and differ mainly in timing. Inter-patient S detection is a known open problem: published deep models often report S F1 well below 0.5 on DS2.
- **F (fusion)** beats are rare (388 in DS2, mostly from one patient) and fall between N and V, so almost every inter-patient model scores poorly on them.

## 🧠 Method

```mermaid
flowchart LR
    A[MIT-BIH MLII lead<br/>360 Hz] --> B[Baseline removal<br/>200 + 600 ms median filters]
    B --> C[Beat windows<br/>256 samples around R peak<br/>z-scored]
    B --> D[RR features<br/>normalised by the patient's<br/>own median RR]
    C --> E[1D-CNN<br/>4 conv blocks → GAP]
    D --> F[MLP]
    E & F --> G[Linear head<br/>N · S · V · F]
    E -. exact CAM .-> H[Explanation map]
```

| Choice | Why |
|---|---|
| **Inter-patient split + patient-wise validation** | Model selection uses 4 held-out DS1 *patients*. A random validation split scored 0.90 F1 while the test score was 0.41, which is pure patient leakage |
| **RR intervals divided by each patient's median RR** | Prematurity is relative: a 600 ms interval is early for a slow heart and normal for a fast one |
| **Single linear head over global-average-pooled features** | Makes the **CAM exact** for the waveform branch, exported as a second ONNX output, so the browser draws real explanations instead of approximations |
| **Class-weighted loss + augmentation** (time-stretch, baseline drift, amplitude, noise) | 38k N beats vs a few hundred S/F beats; augmentation fights patient-specific morphology overfitting |
| **ONNX + WebAssembly** | Zero backend, private by design (the signal never leaves the browser), deploys as a static site |
| **Training in GitHub Actions** | Reproducible: every change to `pipeline/` retrains the model from PhysioNet and commits the new ONNX model and metrics |

## 🚀 Run it

```bash
git clone https://github.com/hariprabhu80183/ecg-arrhythmia-ai.git && cd ecg-arrhythmia-ai
npx serve .                      # web app at http://localhost:3000
npm test                         # signal-processing unit tests

# retrain (downloads MIT-BIH, ~100 MB)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r pipeline/requirements.txt
cd pipeline && python train.py --epochs 20
```

## 🗂 Structure

```
pipeline/data.py     # PhysioNet loading, baseline removal, AAMI mapping, RR features, DS1/DS2
pipeline/model.py    # 1D-CNN + RR MLP, exact CAM output
pipeline/train.py    # training, inter-patient evaluation, ONNX export (verified vs PyTorch)
public/model/        # ecg_cnn.onnx (written by CI)
public/data/         # metrics.json + demo segments from unseen DS2 patients
src/ecg.js           # beat windowing / z-score / CAM upsampling (mirrors the Python pipeline)
src/app.js           # monitor, beat inspector, model card
```

## 🛣 Next steps

- [ ] Add a second lead (V1) as an extra input channel
- [ ] Patient-adaptive fine-tuning using the first 5 minutes of each recording (the AAMI "local" protocol)
- [ ] Integrated Gradients as a second explanation method, and a comparison against CAM
- [ ] Evaluate on the INCART and SVDB databases for cross-dataset generalisation

## ⚠️ Disclaimer

This is a research and education demo. **It is not a medical device** and must not be used for diagnosis.

## References

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol 2001. Data via [PhysioNet](https://physionet.org/content/mitdb/1.0.0/).
- de Chazal P, O'Dwyer M, Reilly RB. *Automatic classification of heartbeats using ECG morphology and heartbeat interval features.* IEEE TBME 2004.
- Zhou B, et al. *Learning Deep Features for Discriminative Localization (CAM).* CVPR 2016.

---

<div align="center">
Built by <a href="https://www.linkedin.com/in/hari-prabhu-naraharisetty-46572b336">Hari Prabhu Naraharisetty</a> · B.Tech AI & Data Science, KL University
</div>
