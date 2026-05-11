/* ─── How It Works — Canvas Drawings & Animations ──────────────────────── */

// ── Healthy vs PD Waveform comparison ─────────────────────────────────────
function drawComparisonWave(canvasId, isPD) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = isPD ? '#ef4444' : '#22c55e';
  ctx.lineWidth = 2;
  ctx.beginPath();

  const points = 200;
  for (let i = 0; i <= points; i++) {
    const x = (i / points) * W;
    const t = (i / points) * Math.PI * 8;
    let y = H / 2;

    if (!isPD) {
      // Clean, smooth wave
      y += Math.sin(t) * 22 + Math.sin(t * 0.5) * 8;
    } else {
      // Tremor — irregular, jittery
      const tremor = Math.sin(t * 3.7) * 6 + Math.sin(t * 7.1) * 4;
      y += Math.sin(t) * 18 + tremor + (Math.random() - 0.5) * 5;
    }

    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();
}

drawComparisonWave('healthyWaveCanvas', false);
drawComparisonWave('pdWaveCanvas', true);

// ── Mini spectrogram in pipeline ───────────────────────────────────────────
function drawMiniSpec() {
  const canvas = document.getElementById('miniSpec');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  const nMels = 32, nFrames = 64;
  const cellW = W / nFrames, cellH = H / nMels;

  for (let m = 0; m < nMels; m++) {
    for (let t = 0; t < nFrames; t++) {
      // Simulate a voice-like spectrogram pattern
      const freqPattern = Math.exp(-m / 12) + 0.2 * Math.sin(m * 0.5);
      const timePattern = Math.sin(t * 0.4) * 0.4 + 0.6;
      const noise       = Math.random() * 0.2;
      const v = Math.min(1, Math.max(0, freqPattern * timePattern + noise));

      const r = Math.round(v < 0.5 ? v * 2 * 30  : 30  + (v - 0.5) * 2 * 225);
      const g = Math.round(v < 0.5 ? v * 2 * 150 : 150 + (v - 0.5) * 2 * 105);
      const b = Math.round(v < 0.5 ? 50 + v * 2 * 150 : 200 - (v - 0.5) * 2 * 150);

      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(t * cellW, (nMels - 1 - m) * cellH, cellW + 1, cellH + 1);
    }
  }
}

drawMiniSpec();

// ── Animate pipeline steps on scroll ─────────────────────────────────────
const pipelineSteps = document.querySelectorAll('.pipeline-step');
const observer = new IntersectionObserver(entries => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.style.opacity = '1';
      entry.target.style.transform = 'translateY(0)';
    }
  });
}, { threshold: 0.15 });

pipelineSteps.forEach((step, i) => {
  step.style.opacity = '0';
  step.style.transform = 'translateY(24px)';
  step.style.transition = `opacity 0.5s ease ${i * 0.1}s, transform 0.5s ease ${i * 0.1}s`;
  observer.observe(step);
});

// ── Animate arch boxes on scroll ───────────────────────────────────────────
const archBoxes = document.querySelectorAll('.arch-box');
const archObs   = new IntersectionObserver(entries => {
  entries.forEach((entry, i) => {
    if (entry.isIntersecting) {
      entry.target.style.opacity = '1';
      entry.target.style.transform = 'scale(1)';
    }
  });
}, { threshold: 0.2 });

archBoxes.forEach((box, i) => {
  box.style.opacity = '0';
  box.style.transform = 'scale(0.92)';
  box.style.transition = `opacity 0.4s ease ${i * 0.07}s, transform 0.4s ease ${i * 0.07}s`;
  archObs.observe(box);
});
