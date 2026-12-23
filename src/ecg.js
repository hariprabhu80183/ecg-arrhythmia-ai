// Signal helpers shared by the app and the tests. Must match pipeline/data.py exactly.
export const PRE = 99;
export const POST = 157;
export const WIN = PRE + POST; // 256 samples = 0.71 s at 360 Hz
export const CLASSES = ['N', 'S', 'V', 'F'];
export const CLASS_INFO = {
  N: { name: 'Normal', color: '#3fb950', desc: 'Normal or bundle-branch-block beat: narrow QRS, regular timing, preceded by a P wave.' },
  S: { name: 'Supraventricular ectopic', color: '#e3b341', desc: 'Premature beat from the atria or AV junction: normal-looking QRS that arrives early (short pre-RR).' },
  V: { name: 'Ventricular ectopic', color: '#f85149', desc: 'PVC: wide, bizarre QRS with no preceding P wave, usually followed by a compensatory pause.' },
  F: { name: 'Fusion', color: '#bc8cff', desc: 'Fusion of a normal and a ventricular beat: a shape halfway between N and V.' },
  Q: { name: 'Unclassifiable / paced', color: '#8b949e', desc: 'Not one of the four AAMI classes the model predicts.' },
};

/** Z-scored 256-sample window around the R peak at sample index `i`. */
export function beatWindow(signal, i, scale = 1000) {
  const w = new Float32Array(WIN);
  let mean = 0;
  for (let k = 0; k < WIN; k++) {
    const idx = Math.min(signal.length - 1, Math.max(0, i - PRE + k));
    w[k] = signal[idx] / scale;
    mean += w[k];
  }
  mean /= WIN;
  let v = 0;
  for (let k = 0; k < WIN; k++) v += (w[k] - mean) ** 2;
  const sd = Math.sqrt(v / WIN) + 1e-6;
  for (let k = 0; k < WIN; k++) w[k] = (w[k] - mean) / sd;
  return w;
}

export function softmax(logits) {
  const m = Math.max(...logits);
  const e = logits.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

/** Linear-interpolate a coarse CAM (e.g. 32 steps) to `n` samples, keep positive evidence, scale to [0, 1]. */
export function upsampleCam(cam, n = WIN) {
  const out = new Float32Array(n);
  const m = cam.length;
  for (let i = 0; i < n; i++) {
    const x = ((i + 0.5) / n) * m - 0.5;
    const a = Math.max(0, Math.min(m - 1, Math.floor(x)));
    const b = Math.min(m - 1, a + 1);
    const t = Math.max(0, Math.min(1, x - a));
    out[i] = Math.max(0, cam[a] * (1 - t) + cam[b] * t);
  }
  const hi = Math.max(...out) || 1;
  return out.map((v) => v / hi);
}

/** Heart rate in bpm from pre-RR intervals (seconds) of the most recent beats. */
export function heartRate(preRRs) {
  const xs = preRRs.filter((x) => x > 0.2 && x < 3);
  if (!xs.length) return null;
  const sorted = [...xs].sort((a, b) => a - b);
  return Math.round(60 / sorted[Math.floor(sorted.length / 2)]);
}
