import { test } from 'node:test';
import assert from 'node:assert/strict';
import { beatWindow, softmax, upsampleCam, heartRate, WIN, PRE } from '../src/ecg.js';

test('beat window is 256 samples, z-scored, centred on the R peak', () => {
  const sig = Array.from({ length: 2000 }, (_, k) => (k === 1000 ? 1500 : 0));
  const w = beatWindow(sig, 1000);
  assert.equal(w.length, WIN);
  const mean = w.reduce((a, b) => a + b, 0) / WIN;
  const sd = Math.sqrt(w.reduce((a, b) => a + (b - mean) ** 2, 0) / WIN);
  assert.ok(Math.abs(mean) < 1e-5 && Math.abs(sd - 1) < 1e-3);
  assert.equal(w.indexOf(Math.max(...w)), PRE);
});

test('beat window pads at the signal edges', () => {
  assert.equal(beatWindow([1, 2, 3], 1).length, WIN);
});

test('softmax sums to 1 and is stable for large logits', () => {
  const p = softmax([1000, 1001, 999, 0]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.equal(p.indexOf(Math.max(...p)), 1);
});

test('CAM upsampling keeps positive evidence in [0, 1]', () => {
  const c = upsampleCam([-1, 0, 2, 4], 16);
  assert.equal(c.length, 16);
  assert.ok(Math.max(...c) === 1 && Math.min(...c) === 0);
});

test('heart rate uses the median RR and ignores artefacts', () => {
  assert.equal(heartRate([0.8, 0.8, 0.82, 0.05, 0.79]), 75);
  assert.equal(heartRate([]), null);
});
