'use strict';
const $ = s => document.querySelector(s);

/* ---------- Scoreboard ---------- */
const rows = [
  ['Face alignment', 'Error rate, lower is better', 'Without it', 25.4, '25.4%', 'With it', 2.9, '2.9%', 'Yes', 'yes'],
  ['HisabDo vector search', 'Time per search, lower is better', 'Before', 1168, '1,168 ms', 'After', 334, '334 ms', 'Yes', 'yes'],
  ['FlyRank page ranking', 'Precision in the top 50, higher is better', 'Simple rule', .92, '0.92', 'Best model', .92, '0.92', 'Tied', 'tie'],
  ['Premier League forecast', 'Log loss on 1,140 matches, lower is better', 'Bookmaker', .966, '0.966', 'Best model', .976, '0.976', 'No', 'no']
];
$('#rows').innerHTML = rows.map(([n, m, bl, b, bt, ml, v, vt, out, c]) => {
  const top = Math.max(b, v), w = x => `calc((100% - 84px) * ${(x / top).toFixed(3)})`;
  return `<div class="row ${c}"><div><h3>${n}</h3><p class="meta">${m}</p></div><div>
  <div class="bar"><span>${bl}</span><div><i style="width:${w(b)}"></i><b>${bt}</b></div></div>
  <div class="bar me"><span>${ml}</span><div><i style="width:${w(v)}"></i><b>${vt}</b></div></div></div><div class="out">${out}</div></div>`;
}).join('');

/* ---------- More projects ---------- */
const G = 'https://github.com/huzaifaguru/', P = 'https://huzaifaguru.github.io/';
const more = [
  ['Premier League predictor', 'Trained on 26 seasons and compared with the bookmakers. An Elo rating alone gets close to the full 65-input model.', 'premier-league-match-predictor', 'https://premier-league-match-predictor-b.streamlit.app/'],
  ['Glance', 'Chrome extension that describes images for screen reader users. Private pages never leave the computer.', 'glance-hybrid-ai', P + 'glance-hybrid-ai/'],
  ['Neural network verification', 'Proves the range a network\'s output can take, using an exact solver. Team of 3.', 'nn-verification-airquality', P + 'nn-verification-airquality/'],
  ['ShiftLens', 'Checks CCTV frames against a site\'s own safety rules with a vision model on AMD GPUs.', 'shiftlens'],
  ['ECHO', 'Solo entry in a quantum computing contest. Qiskit circuits show that entanglement can\'t send a message.', 'echo-quantathon'],
  ['NED attendance tracker', 'Upload the portal PDF and see how many classes you can still miss. It stays in your browser.', 'ned-attendance-tracker', P + 'ned-attendance-tracker/'],
  ['Feed ranking simulator', 'Does a social feed need a full sort, or only the top posts? Benchmarked up to 100,000 posts. Team of 3.', 'feed-ranking-simulator', P + 'feed-ranking-simulator/'],
  ['Nova study chatbot', 'Flask and Gemini, with streamed replies, saved chats and voice.', 'AI-chatbot', 'https://drive.google.com/file/d/1TR9DkvgVbHYPbYwJ2CjcitE_CSMoFpld/view']
];
$('#list').innerHTML = more.map(([n, d, r, live]) =>
  `<li><h3>${n}</h3><p>${d}</p><p class="links">${live ? `<a href="${live}" aria-label="Open ${n}">Open</a>` : ''}<a href="${G + r}" aria-label="${n} code">Code</a></p></li>`).join('');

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
  const B = [29, 59, 209], R = [207, 58, 20];
  let W = 0, Ht = 0, img, pts = [], w, m, s2, g = new Float64Array(NP), t = 0, kind = 'spiral', add = 1, seen = true, frame = 0;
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
    if (W > 820) return { cx: W * .73, cy: free * .53, k: Math.min(W * .22, free * .38) / 2.2 };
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
      cx.fillStyle = p.c ? '#9fb4ff' : '#ffc09a'; cx.strokeStyle = '#12141c'; cx.lineWidth = 1.5;
      cx.fill(); cx.stroke();
    }
  }
  function stats() {
    let ok = 0, n = 0, blue = 0, tr = 0;
    for (const p of pts) if (!p.test) { tr++; blue += p.c; }
    const guess = blue * 2 >= tr ? 1 : 0; let bs = 0;
    for (const p of pts) if (p.test) { n++; ok += (forward(p.x, p.y) > .5 ? 1 : 0) === p.c; bs += p.c === guess; }
    $('#step').textContent = t.toLocaleString('en');
    $('#acc').textContent = Math.round(ok / n * 100) + '%'; $('#base').textContent = Math.round(bs / n * 100) + '%';
    $('#say').textContent = t >= MAX ? 'Trained. Click to add points and it learns again.'
      : 'A neural network is training in your browser.';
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
    for (let i = 0; i < 5; i++) pts.push({ x: (e.clientX - r.left - v.cx) / v.k + noise(.14), y: (e.clientY - r.top - v.cy) / v.k + noise(.14), c: add, test: false });
    t = Math.min(t, MAX - 900);
    if (calm) while (t < MAX) train();
    draw(); stats();
  });
  document.querySelectorAll('[data-set]').forEach(b => b.onclick = () => {
    document.querySelectorAll('[data-set]').forEach(o => o.setAttribute('aria-pressed', o === b));
    kind = b.dataset.set; data(); init();
  });
  $('#cls').onclick = () => { add = 1 - add; $('#cls b').textContent = add ? 'blue' : 'orange'; };
  $('#again').onclick = () => { data(); init(); };
  new IntersectionObserver(e => { seen = e[0].isIntersecting; }).observe(cv);
  data(); size(); init(); stats();
  new ResizeObserver(size).observe(cv);
  if (document.fonts) document.fonts.ready.then(size);
  if (!calm) loop();
}
