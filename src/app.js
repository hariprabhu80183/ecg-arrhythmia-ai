import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import { CLASSES, CLASS_INFO, PRE, POST, WIN, beatWindow, softmax, upsampleCam, heartRate } from './ecg.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;

const $ = (s) => document.querySelector(s);
const S = { session: null, records: [], rec: null, beats: [], t: 0, playing: true, speed: 2, last: 0, selected: -1, metrics: null };
const WINDOW_S = 6; // seconds visible on the monitor
const color = (c) => CLASS_INFO[c]?.color || '#8b949e';

/* ---------------- inference ---------------- */
async function classify(rec) {
  const sig = rec.signal;
  const n = rec.beats.length;
  const beat = new Float32Array(n * WIN);
  const NF = rec.beats[0]?.f?.length || 4; // RR features fed to the model
  const rr = new Float32Array(n * NF);
  rec.beats.forEach((b, k) => { beat.set(beatWindow(sig, b.i, rec.scale), k * WIN); rr.set(b.f || b.rr, k * NF); });
  const out = await S.session.run({
    beat: new ort.Tensor('float32', beat, [n, 1, WIN]),
    rr: new ort.Tensor('float32', rr, [n, NF]),
  });
  const L = out.cam.dims[2];
  return rec.beats.map((b, k) => {
    const probs = softmax(Array.from(out.logits.data.slice(k * 4, k * 4 + 4)));
    const pred = probs.indexOf(Math.max(...probs));
    const camAll = CLASSES.map((_, c) => Array.from(out.cam.data.slice((k * 4 + c) * L, (k * 4 + c + 1) * L)));
    return { ...b, probs, pred: CLASSES[pred], cam: upsampleCam(camAll[pred]), window: beat.slice(k * WIN, (k + 1) * WIN) };
  });
}

async function loadRecord(idx) {
  S.rec = S.records[idx];
  $('#recDesc').textContent = S.rec.description;
  S.beats = await classify(S.rec);
  S.t = 1.5;
  S.selected = -1;
  $('#insp').hidden = true; $('#inspEmpty').hidden = false;
  drawTimeline();
}

/* ---------------- monitor ---------------- */
const mon = $('#monitor');
const mctx = mon.getContext('2d');
function fit(cv) {
  const dpr = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  cv.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawMonitor() {
  const W = mon.clientWidth; const H = mon.clientHeight; const rec = S.rec;
  mctx.fillStyle = '#040806'; mctx.fillRect(0, 0, W, H);
  if (!rec) return;
  const fs = rec.fs; const pxPerS = W / WINDOW_S;
  const t1 = S.t; const t0 = t1 - WINDOW_S;
  // ECG paper grid: 0.2 s major, 0.04 s minor
  const offset = (t0 % 0.2) * pxPerS;
  mctx.lineWidth = 1;
  for (let k = -1; k < WINDOW_S / 0.04 + 2; k++) {
    const x = k * 0.04 * pxPerS - (t0 % 0.04) * pxPerS;
    mctx.strokeStyle = '#0b1f13'; mctx.beginPath(); mctx.moveTo(x, 0); mctx.lineTo(x, H); mctx.stroke();
  }
  for (let k = -1; k < WINDOW_S / 0.2 + 2; k++) {
    const x = k * 0.2 * pxPerS - offset;
    mctx.strokeStyle = '#123a22'; mctx.beginPath(); mctx.moveTo(x, 0); mctx.lineTo(x, H); mctx.stroke();
  }
  const mid = H * 0.6; const mvPx = H / 4.2;
  for (let y = mid % (mvPx / 2); y < H; y += mvPx / 2) {
    mctx.strokeStyle = '#0f2e1b'; mctx.beginPath(); mctx.moveTo(0, y); mctx.lineTo(W, y); mctx.stroke();
  }
  // trace
  const s0 = Math.max(0, Math.floor(t0 * fs)); const s1 = Math.min(rec.signal.length, Math.floor(t1 * fs));
  mctx.save();
  mctx.shadowColor = '#39ff88'; mctx.shadowBlur = 8; mctx.strokeStyle = '#39ff88'; mctx.lineWidth = 1.8;
  mctx.beginPath();
  for (let s = s0; s < s1; s++) {
    const x = (s / fs - t0) * pxPerS; const y = mid - (rec.signal[s] / rec.scale) * mvPx;
    s === s0 ? mctx.moveTo(x, y) : mctx.lineTo(x, y);
  }
  mctx.stroke(); mctx.restore();
  // playhead glow
  const g = mctx.createLinearGradient(W - 40, 0, W, 0); g.addColorStop(0, '#39ff8800'); g.addColorStop(1, '#39ff8833');
  mctx.fillStyle = g; mctx.fillRect(W - 40, 0, 40, H);
  // beat labels
  mctx.textAlign = 'center';
  S.beats.forEach((b, k) => {
    const ts = b.i / fs; if (ts < t0 || ts > t1 - 0.05) return;
    const x = (ts - t0) * pxPerS;
    const wrong = b.label !== 'Q' && b.label !== b.pred;
    if (k === S.selected) { mctx.fillStyle = '#ffffff14'; mctx.fillRect(x - (PRE / fs) * pxPerS, 0, (WIN / fs) * pxPerS, H); }
    mctx.fillStyle = color(b.pred); mctx.font = '700 15px Inter, system-ui, sans-serif';
    mctx.fillText(b.pred, x, 22);
    mctx.font = '600 10px ' + getComputedStyle(document.body).getPropertyValue('--mono');
    mctx.fillStyle = '#8792a6';
    mctx.fillText(`${Math.round(b.probs[CLASSES.indexOf(b.pred)] * 100)}%`, x, 35);
    if (wrong) { mctx.fillStyle = '#f85149'; mctx.fillText(`✗ ann ${b.label}`, x, 48); }
  });
  $('#clock').textContent = `${Math.floor(t1 / 60)}:${String(Math.floor(t1 % 60)).padStart(2, '0')}`;
}

function updateStats() {
  const shown = S.beats.filter((b) => b.i / S.rec.fs <= S.t);
  $('#hr').textContent = heartRate(shown.slice(-8).map((b) => b.rr[0])) ?? '--';
  const counts = Object.fromEntries(CLASSES.map((c) => [c, 0]));
  let agree = 0; let scored = 0;
  shown.forEach((b) => { counts[b.pred]++; if (b.label !== 'Q') { scored++; if (b.label === b.pred) agree++; } });
  $('#counts').innerHTML = CLASSES.map((c) => `<span style="color:${color(c)}">${c} ${counts[c]}</span>`).join('') +
    `<span>agreement with cardiologists ${scored ? Math.round((100 * agree) / scored) : 0}%</span>`;
}

/* ---------------- timeline ---------------- */
const tl = $('#timeline');
function drawTimeline() {
  fit(tl);
  const c = tl.getContext('2d'); const W = tl.clientWidth; const H = tl.clientHeight;
  const dur = S.rec.signal.length / S.rec.fs;
  c.fillStyle = '#10141c'; c.fillRect(0, 0, W, H);
  S.beats.forEach((b) => {
    const x = (b.i / S.rec.fs / dur) * W;
    c.fillStyle = color(b.pred); c.globalAlpha = b.pred === 'N' ? 0.45 : 1;
    c.fillRect(x - 1, b.pred === 'N' ? 8 : 2, b.pred === 'N' ? 2 : 3, b.pred === 'N' ? H - 16 : H - 4);
  });
  c.globalAlpha = 1;
  const x = (S.t / dur) * W; c.fillStyle = '#fff'; c.fillRect(x - 1, 0, 2, H);
}
tl.onclick = (e) => {
  const r = tl.getBoundingClientRect(); const dur = S.rec.signal.length / S.rec.fs;
  S.t = Math.max(WINDOW_S * 0.3, ((e.clientX - r.left) / r.width) * dur); drawMonitor(); updateStats(); drawTimeline();
};

/* ---------------- inspector ---------------- */
const bc = $('#beat');
function inspect(k) {
  S.selected = k; const b = S.beats[k]; if (!b) return;
  $('#insp').hidden = false; $('#inspEmpty').hidden = true;
  const info = CLASS_INFO[b.pred];
  $('#iPred').innerHTML = `<span style="color:${info.color}">${b.pred} · ${info.name}</span>`;
  $('#iTruth').innerHTML = b.label === 'Q' ? 'annotation: not an AAMI N/S/V/F beat'
    : b.label === b.pred ? `✓ matches cardiologist annotation (${b.label})` : `<span class="x">✗ cardiologist annotated ${b.label} · ${CLASS_INFO[b.label].name}</span>`;
  fit(bc);
  const c = bc.getContext('2d'); const W = bc.clientWidth; const H = bc.clientHeight;
  c.clearRect(0, 0, W, H);
  const lo = Math.min(...b.window); const hi = Math.max(...b.window);
  const X = (i) => 10 + (i / (WIN - 1)) * (W - 20); const Y = (v) => H - 14 - ((v - lo) / (hi - lo || 1)) * (H - 40);
  for (let i = 0; i < WIN; i++) { c.fillStyle = `rgba(255,107,107,${(b.cam[i] * 0.55).toFixed(3)})`; c.fillRect(X(i), 0, (W - 20) / WIN + 0.6, H); }
  c.strokeStyle = '#ffffff22'; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(X(PRE), 0); c.lineTo(X(PRE), H); c.stroke(); c.setLineDash([]);
  c.fillStyle = '#8792a6'; c.font = '10px sans-serif'; c.fillText('R peak', X(PRE) + 4, 12);
  c.fillText(`−${Math.round((PRE / 360) * 1000)} ms`, 12, H - 3); c.textAlign = 'right'; c.fillText(`+${Math.round((POST / 360) * 1000)} ms`, W - 12, H - 3); c.textAlign = 'left';
  c.strokeStyle = '#39ff88'; c.lineWidth = 2; c.shadowColor = '#39ff88'; c.shadowBlur = 6; c.beginPath();
  b.window.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v)))); c.stroke(); c.shadowBlur = 0;
  $('#probs').innerHTML = CLASSES.map((cl, i) => `<div class="row"><span style="color:${color(cl)}">${cl} · ${CLASS_INFO[cl].name}</span>
    <div class="bar"><i style="width:${(b.probs[i] * 100).toFixed(1)}%;background:${color(cl)}"></i></div><span class="pct">${(b.probs[i] * 100).toFixed(1)}%</span></div>`).join('');
  const ms = (v) => `${Math.round(v * 1000)} ms`;
  $('#rr').innerHTML = `<div><span>pre-RR</span><b>${ms(b.rr[0])}</b></div><div><span>post-RR</span><b>${ms(b.rr[1])}</b></div>
    <div><span>local avg RR</span><b>${ms(b.rr[2])}</b></div><div><span>prematurity</span><b>${b.rr[3].toFixed(2)}×</b></div>`;
  $('#iDesc').textContent = info.desc;
  drawMonitor();
}
mon.onclick = (e) => {
  const r = mon.getBoundingClientRect(); const t = S.t - WINDOW_S + ((e.clientX - r.left) / r.width) * WINDOW_S;
  let best = -1; let bd = 0.4;
  S.beats.forEach((b, k) => { const d = Math.abs(b.i / S.rec.fs - t); if (d < bd && b.i / S.rec.fs <= S.t) { bd = d; best = k; } });
  if (best >= 0) { setPlaying(false); inspect(best); }
};

/* ---------------- model card ---------------- */
function modelCard(m) {
  $('#mcSub').textContent = `· trained ${m.trained}`;
  $('#kpis').innerHTML = `<div><b>${(m.accuracy * 100).toFixed(1)}%</b><span>accuracy (unseen patients)</span></div>
    <div><b>${m.macro_f1.toFixed(3)}</b><span>macro F1</span></div><div><b>${(m.params / 1000).toFixed(0)}k</b><span>params · ${m.onnx_kb} KB ONNX</span></div>`;
  $('#perClass').innerHTML = '<tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Beats</th></tr>' + m.classes.map((c) => {
    const p = m.per_class[c];
    return `<tr><td style="color:${color(c)}">${c} · ${CLASS_INFO[c].name}</td><td>${p.precision.toFixed(3)}</td><td>${p.recall.toFixed(3)}</td><td>${p.f1.toFixed(3)}</td><td>${p.support.toLocaleString()}</td></tr>`;
  }).join('');
  const cm = m.confusion;
  let html = '<div class="h"></div>' + m.classes.map((c) => `<div class="h" style="color:${color(c)}">${c}</div>`).join('');
  cm.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0) || 1;
    html += `<div class="h" style="color:${color(m.classes[i])}">${m.classes[i]}</div>` + row.map((v, j) => {
      const f = v / tot; const base = i === j ? '63,185,80' : '248,81,73';
      return `<div title="${(f * 100).toFixed(1)}% of true ${m.classes[i]}" style="background:rgba(${base},${(0.08 + f * 0.8).toFixed(2)})">${v.toLocaleString()}</div>`;
    }).join('');
  });
  $('#cm').innerHTML = html;
  const cv = $('#curves'); fit(cv); const c = cv.getContext('2d'); const W = cv.clientWidth; const H = cv.clientHeight;
  const n = m.curves.length; const X = (i) => 30 + (i / Math.max(1, n - 1)) * (W - 40);
  const maxL = Math.max(...m.curves.map((e) => e.train_loss));
  c.strokeStyle = '#252d3b'; for (let k = 0; k <= 4; k++) { const y = 10 + k * (H - 30) / 4; c.beginPath(); c.moveTo(30, y); c.lineTo(W - 10, y); c.stroke(); }
  const line = (key, scale, col) => { c.strokeStyle = col; c.lineWidth = 2; c.beginPath(); m.curves.forEach((e, i) => { const y = 10 + (1 - e[key] / scale) * (H - 30); i ? c.lineTo(X(i), y) : c.moveTo(X(i), y); }); c.stroke(); };
  line('train_loss', maxL, '#79c0ff'); line('val_macro_f1', 1, '#3fb950');
  c.fillStyle = '#8792a6'; c.font = '11px sans-serif'; c.fillText('epoch →', W - 60, H - 4);
  c.fillStyle = '#79c0ff'; c.fillText('loss', 34, H - 4); c.fillStyle = '#3fb950'; c.fillText('val macro-F1', 70, H - 4);
  $('#mcNote').innerHTML = `Protocol: ${m.protocol}. Trained on ${m.train_beats.toLocaleString()} beats from 18 patients (DS1, with 4 more held out for model selection), tested on ${m.test_beats.toLocaleString()} beats from 22 <b>different</b> patients (DS2). ` +
    'Inter-patient scores are much lower than random-split scores reported in many papers. That is expected: random splits leak the same patient into train and test.';
}

/* ---------------- loop & controls ---------------- */
function setPlaying(p) { S.playing = p; $('#play').textContent = p ? '❚❚ Pause' : '▶ Play'; }
function frame(ts) {
  const dt = S.last ? (ts - S.last) / 1000 : 0; S.last = ts;
  if (S.playing && S.rec) {
    S.t += dt * S.speed;
    const dur = S.rec.signal.length / S.rec.fs;
    if (S.t > dur) S.t = 1.5;
    drawMonitor(); updateStats();
    if (Math.floor(ts / 250) !== Math.floor((ts - dt * 1000) / 250)) drawTimeline();
  }
  requestAnimationFrame(frame);
}

async function boot() {
  const [recs, metrics] = await Promise.all([fetch('public/data/records.json').then((r) => r.json()), fetch('public/data/metrics.json').then((r) => r.json())]);
  S.records = recs.records; S.metrics = metrics;
  $('#legend').innerHTML = CLASSES.map((c) => `<span><b style="color:${color(c)}">${c}</b> ${CLASS_INFO[c].name}</span>`).join('');
  $('#record').innerHTML = S.records.map((r, i) => `<option value="${i}">#${r.name} · ${r.beats.length} beats</option>`).join('');
  modelCard(metrics);
  fit(mon);
  try {
    S.session = await ort.InferenceSession.create('public/model/ecg_cnn.onnx', { executionProviders: ['wasm'] });
    $('#status').textContent = 'model running locally ✓'; $('#status').className = 'pill ok';
  } catch (e) {
    $('#status').textContent = 'model failed to load'; $('#status').className = 'pill err'; console.error(e); return;
  }
  await loadRecord(0);
  $('#record').onchange = (e) => loadRecord(Number(e.target.value));
  $('#play').onclick = () => setPlaying(!S.playing);
  $('#speed').onchange = (e) => { S.speed = Number(e.target.value); };
  $('#nextAbn').onclick = () => {
    const k = S.beats.findIndex((b) => b.pred !== 'N' && b.i / S.rec.fs > S.t + 0.1);
    const j = k >= 0 ? k : S.beats.findIndex((b) => b.pred !== 'N');
    if (j < 0) return;
    S.t = S.beats[j].i / S.rec.fs + 2.5; setPlaying(false); inspect(j); updateStats(); drawTimeline();
  };
  window.addEventListener('resize', () => { fit(mon); drawMonitor(); drawTimeline(); if (S.selected >= 0) inspect(S.selected); });
  requestAnimationFrame(frame);
}

boot();
