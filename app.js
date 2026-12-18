'use strict';
const $ = s => document.querySelector(s);

/* ---------- StepGuard example ---------- */
{
  const li = [...document.querySelectorAll('#chain li')], btn = $('#check'), v = $('#verdict');
  const res = [['ok', 'Supported'], ['ok', 'Supported'], ['bad', 'First wrong step'], ['after', 'Built on the error']];
  const start = v.textContent;
  let done = false;
  btn.onclick = () => {
    if (done) {
      li.forEach(e => { e.className = ''; e.removeAttribute('data-r'); });
      v.textContent = start; btn.textContent = 'Check the steps'; done = false; return;
    }
    btn.disabled = true;
    res.forEach(([c, t], i) => setTimeout(() => {
      li[i].className = c; li[i].dataset.r = t;
      if (i === 3) {
        v.textContent = 'The evidence says Islamabad, but the reasoning step says Lahore. This is a scripted example of the method.';
        btn.textContent = 'Reset'; btn.disabled = false; done = true;
      }
    }, 350 * i));
  };
}

/* ---------- Hero: a 2-12-12-1 network trained with Adam ---------- */
{
  const cv = $('#field'), cx = cv.getContext('2d'), low = document.createElement('canvas'), lx = low.getContext('2d');
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const H = 12, MAX = 2400, NP = 3 * H + H * (H + 1) + H + 1;
  const B = [37, 52, 84], R = [18, 26, 43];
  let W = 0, Ht = 0, img, pts = [], w, m, s2, g = new Float64Array(NP), t = 0, kind = 'spiral', seen = true, frame = 0;
  const a1 = new Float64Array(H), a2 = new Float64Array(H), d1 = new Float64Array(H), d2 = new Float64Array(H);
  const O2 = 3 * H, O3 = O2 + H * (H + 1);

  function forward(x, y) {
    for (let i = 0; i < H; i++) a1[i] = Math.tanh(w[3 * i] * x + w[3 * i + 1] * y + w[3 * i + 2]);
    let o = w[O3 + H];
    for (let j = 0; j < H; j++) {
      const k = O2 + j * (H + 1); let z = w[k + H];
      for (let i = 0; i < H; i++) z += w[k + i] * a1[i];
      a2[j] = Math.tanh(z); o += w[O3 + j] * a2[j];
    }
    return 1 / (1 + Math.exp(-o));
  }
  function train() {
    g.fill(0); let n = 0;
    for (const p of pts) {
      if (p.test) continue; n++;
      const e = forward(p.x, p.y) - p.c;
      for (let j = 0; j < H; j++) { g[O3 + j] += e * a2[j]; d2[j] = e * w[O3 + j] * (1 - a2[j] * a2[j]); }
      g[O3 + H] += e; d1.fill(0);
      for (let j = 0; j < H; j++) {
        const k = O2 + j * (H + 1);
        for (let i = 0; i < H; i++) { g[k + i] += d2[j] * a1[i]; d1[i] += d2[j] * w[k + i]; }
        g[k + H] += d2[j];
      }
      for (let i = 0; i < H; i++) { const d = d1[i] * (1 - a1[i] * a1[i]); g[3 * i] += d * p.x; g[3 * i + 1] += d * p.y; g[3 * i + 2] += d; }
    }
    t++;
    const c1 = 1 - Math.pow(.9, t), c2 = 1 - Math.pow(.999, t);
    for (let i = 0; i < NP; i++) {
      const q = g[i] / n + 1e-4 * w[i];
      m[i] = .9 * m[i] + .1 * q; s2[i] = .999 * s2[i] + .001 * q * q;
      w[i] -= .012 * (m[i] / c1) / (Math.sqrt(s2[i] / c2) + 1e-8);
    }
  }
  const noise = k => (Math.random() + Math.random() + Math.random() - 1.5) * k;
  function data() {
    pts = [];
    for (let i = 0; i < 220; i++) {
      const c = i % 2, u = Math.random(); let x, y;
      if (kind === 'spiral') { const r = .25 + 2 * u, a = r * 2.7 + c * Math.PI; x = r * Math.cos(a) + noise(.16); y = r * Math.sin(a) + noise(.16); }
      else if (kind === 'rings') { const r = c ? .8 * Math.sqrt(u) : 1.6 + .6 * u, a = Math.random() * 6.283; x = r * Math.cos(a) + noise(.15); y = r * Math.sin(a) + noise(.15); }
      else { const a = u * Math.PI; x = c ? 1.35 * Math.cos(a) - .6 : .6 - 1.35 * Math.cos(a); y = (c ? -1.35 * Math.sin(a) + .4 : 1.35 * Math.sin(a) - .4) + noise(.3); x += noise(.3); }
      pts.push({ x, y, c, test: (i >> 1) % 10 > 6 });
    }
  }
  function init() {
    w = new Float64Array(NP); m = new Float64Array(NP); s2 = new Float64Array(NP); t = 0;
    for (let i = 0; i < NP; i++) w[i] = (Math.random() * 2 - 1) * (i < O2 ? 1.5 : .6);
    if (calm) { for (let i = 0; i < MAX; i++) train(); draw(); stats(); }
  }
  /* data space to screen: points sit right of the name, or below it on phones */
  const view = () => {
    const lab = $('.lab').offsetHeight, free = Ht - lab;
    if (W > 900) return { cx: W * .73, cy: free * .53, k: Math.min(W * .22, free * .38) / 2.2 };
    const top = $('.intro').offsetTop + $('.intro').offsetHeight;
    return { cx: W / 2, cy: (top + free) / 2, k: Math.min(W * .42, (free - top) * .45) / 2.2 };
  };
  function size() {
    const d = Math.min(devicePixelRatio || 1, 2); W = cv.clientWidth; Ht = cv.clientHeight;
    cv.width = W * d; cv.height = Ht * d; cx.setTransform(d, 0, 0, d, 0, 0);
    low.width = Math.ceil(W / 7); low.height = Math.ceil(Ht / 7); img = lx.createImageData(low.width, low.height);
    if (w) draw();
  }
  function draw() {
    const v = view(), q = img.data, lw = low.width, lh = low.height;
    for (let j = 0, o = 0; j < lh; j++) for (let i = 0; i < lw; i++, o += 4) {
      const p = forward(((i + .5) / lw * W - v.cx) / v.k, ((j + .5) / lh * Ht - v.cy) / v.k);
      const f = Math.min(1, Math.max(0, (p - .5) * 5 + .5)), dim = .86 + .14 * Math.round(Math.abs(p - .5) * 8) / 4;
      for (let c = 0; c < 3; c++) q[o + c] = (R[c] + (B[c] - R[c]) * f) * dim;
      q[o + 3] = 255;
    }
    lx.putImageData(img, 0, 0); cx.imageSmoothingEnabled = true; cx.imageSmoothingQuality = 'high';
    cx.drawImage(low, 0, 0, W, Ht);
    for (const p of pts) {
      cx.beginPath(); cx.arc(v.cx + p.x * v.k, v.cy + p.y * v.k, p.test ? 4 : 5.5, 0, 6.284);
      cx.fillStyle = p.c ? '#8398be' : '#b9a274'; cx.strokeStyle = '#121a2b'; cx.lineWidth = 1.5;
      cx.fill(); cx.stroke();
    }
  }
  function stats() {
    $('#say').textContent = t >= MAX ? 'Trained. Click anywhere to add points and it learns again.'
      : 'A small neural network is learning to separate these points.';
  }
  function loop() {
    if (seen && !document.hidden && t < MAX) {
      for (let i = 0; i < 6; i++) train();
      if (frame++ % 3 === 0 || t >= MAX) { draw(); stats(); }
    }
    requestAnimationFrame(loop);
  }
  cv.addEventListener('click', e => {
    const r = cv.getBoundingClientRect(), v = view();
    const add = forward((e.clientX - r.left - v.cx) / v.k, (e.clientY - r.top - v.cy) / v.k) > .5 ? 0 : 1; // the opposite group, so the boundary has to move
    for (let i = 0; i < 5; i++) pts.push({ x: (e.clientX - r.left - v.cx) / v.k + noise(.14), y: (e.clientY - r.top - v.cy) / v.k + noise(.14), c: add, test: false });
    t = Math.min(t, MAX - 900);
    if (calm) while (t < MAX) train();
    draw(); stats();
  });
  document.querySelectorAll('[data-set]').forEach(b => b.onclick = () => {
    document.querySelectorAll('[data-set]').forEach(o => o.setAttribute('aria-pressed', o === b));
    kind = b.dataset.set; data(); init();
  });
  $('#again').onclick = () => { data(); init(); };
  new IntersectionObserver(e => { seen = e[0].isIntersecting; }).observe(cv);
  data(); size(); init(); stats();
  new ResizeObserver(size).observe(cv);
  if (document.fonts) document.fonts.ready.then(size);
  if (!calm) loop();
}

document.querySelectorAll('.play').forEach(b => b.addEventListener('click', () => {
  const f = document.createElement('iframe');
  f.src = b.dataset.video;
  f.title = 'Face recognition walkthrough video';
  f.allow = 'autoplay; fullscreen; encrypted-media';
  f.allowFullscreen = true;
  b.parentElement.replaceChildren(f);
}));
