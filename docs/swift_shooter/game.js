/* Paintball Swift Safari — a playful AR paintball game (branch B swifts + branch C
 * spread/hit model, in the browser). Tap to fire paint at swifts flying over the
 * live camera feed; misses come from the marker's dispersion, which grows with
 * range (smaller/farther swift = harder) — the same idea as the simulator's error
 * budget. Nothing is harmed: a tagged swift just gets a paint dot and flits on.
 *
 * Vanilla JS + canvas, single file, no dependencies. Camera needs a secure (https)
 * context — serve via GitHub Pages. Without camera permission it falls back to a
 * drawn sky so it is still playable. */
'use strict';

const cv = document.getElementById('game');
const ctx = cv.getContext('2d');
const video = document.getElementById('cam');
const startEl = document.getElementById('start');

let DPR = Math.min(window.devicePixelRatio || 1, 2);
let W = 0, H = 0;
let useCam = false, started = false, last = 0;

let swifts = [], skySplats = [], tracers = [];
let score = 0, shots = 0, hits = 0, combo = 0, bestCombo = 0;
let ammo = 20, maxAmmo = 20, reloadT = 0;
let spawnT = 0, clouds = [];

// Detection mode (?clip=NAME): targets come from OUR real MOG2 + tracker output
// (clips/NAME.tracks.json over clips/NAME.mp4), so you shoot the swifts the system
// actually detected — closing the loop detection (B) -> target -> spread/hit (C).
const CLIP = new URLSearchParams(location.search).get('clip');
const DETMODE = !!CLIP;
let trk = null;                          // {fps,width,height,n_frames,frames:[[{id,x,y,w,h}]]}
let detTargets = [];                     // current frame targets in canvas coords {id,cx,cy,r}
let vfit = { scale: 1, dx: 0, dy: 0 };   // video -> canvas cover transform
const taggedIds = new Map();             // track id -> time tagged (ms), for the splat flash

function resize() {
  DPR = Math.min(window.devicePixelRatio || 1, 2);
  W = cv.width = Math.floor(window.innerWidth * DPR);
  H = cv.height = Math.floor(window.innerHeight * DPR);
  cv.style.width = window.innerWidth + 'px';
  cv.style.height = window.innerHeight + 'px';
  if (!clouds.length) {
    for (let i = 0; i < 5; i++) {
      clouds.push({ x: Math.random(), y: Math.random() * 0.5, r: 40 + Math.random() * 90 });
    }
  }
}
window.addEventListener('resize', resize);
resize();

// standard normal (Box-Muller)
function gauss() {
  let u = 1 - Math.random(), v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

async function startGame() {
  startEl.style.display = 'none';
  started = true;
  if (DETMODE) {
    try {
      trk = await (await fetch(`clips/${CLIP}.tracks.json`)).json();
      video.src = `clips/${CLIP}.mp4`;
      video.loop = true; video.muted = true; video.playsInline = true;
      await video.play();
      useCam = true;            // reuse the video-draw path for the clip background
    } catch (e) { useCam = false; }
  } else {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } }, audio: false,
      });
      video.srcObject = stream;
      await video.play();
      useCam = true;
    } catch (e) {
      useCam = false;
    }
  }
  last = performance.now();
  requestAnimationFrame(loop);
}
document.getElementById('go').addEventListener('click', startGame);

if (DETMODE) {
  document.querySelector('#start h1').textContent = '🎯 Стрельба по обнаруженным стрижам';
  document.querySelector('#start p').textContent =
    'Цели — стрижи, которых нашёл НАШ детектор (MOG2 + трекер). Зелёные рамки с ' +
    'номерами — его реальный выход на записи. Тапай, чтобы красить обнаруженных; ' +
    'промахи — из-за разброса маркера.';
  const small = document.querySelector('#start .small');
  if (small) small.textContent = 'Камера не нужна — играем по записи с разметкой детектора.';
}

// ---- swift -----------------------------------------------------------------

class Swift {
  constructor() {
    this.x = (0.2 + Math.random() * 0.6) * W;
    this.y = (0.15 + Math.random() * 0.5) * H;
    this.heading = Math.random() * Math.PI * 2;
    this.speed = (0.14 + Math.random() * 0.08) * W;   // px/s
    this.size = (12 + Math.random() * 12) * DPR;       // bigger = nearer = easier
    this.turn = 0;        // rad/s (also the bank)
    this.burst = 0;       // seconds left of a darting burst
    this.flut = 0;        // flutter after being tagged
    this.paint = null;    // {ox, oy} once tagged
  }
  update(dt) {
    // erratic swift flight: random-walk heading + occasional sharp banking bursts
    if (this.burst > 0) this.burst -= dt;
    else if (Math.random() < 0.04) {
      this.burst = 0.15 + Math.random() * 0.35;
      this.turn = (Math.random() < 0.5 ? -1 : 1) * (4 + Math.random() * 6);
    } else {
      this.turn += (gauss() * 2 - this.turn) * dt * 3;
    }
    this.heading += this.turn * dt;
    // steer back toward centre near an edge
    const m = 0.1;
    if (this.x < W * m || this.x > W * (1 - m) || this.y < H * m || this.y > H * (1 - m)) {
      const toC = Math.atan2(H / 2 - this.y, W / 2 - this.x);
      const d = ((toC - this.heading + Math.PI) % (2 * Math.PI)) - Math.PI;
      this.heading += Math.max(-1, Math.min(1, d)) * dt * 3;
    }
    const sp = this.speed * (this.burst > 0 ? 1.7 : 1) * (this.flut > 0 ? 1.5 : 1);
    this.x += Math.cos(this.heading) * sp * dt;
    this.y += Math.sin(this.heading) * sp * dt;
    if (this.flut > 0) this.flut -= dt;
  }
  off() { return this.x < -120 || this.x > W + 120 || this.y < -120 || this.y > H + 120; }
  draw() {
    const s = this.size;
    const bank = Math.max(-1, Math.min(1, this.turn / 8));
    const ax = Math.cos(this.heading), ay = Math.sin(this.heading);   // forward
    const px = -ay, py = ax;                                          // left-perp
    ctx.strokeStyle = 'rgba(26,26,32,0.95)';
    ctx.lineCap = 'round';
    // body
    ctx.lineWidth = Math.max(s * 0.16, 2);
    ctx.beginPath();
    ctx.moveTo(this.x - ax * s * 0.22, this.y - ay * s * 0.22);
    ctx.lineTo(this.x + ax * s * 0.18, this.y + ay * s * 0.18);
    ctx.stroke();
    // swept-back scythe wings, banked into the turn
    ctx.lineWidth = Math.max(s * 0.10, 2);
    for (const [side, scale] of [[1, 1 + 0.25 * bank], [-1, 1 - 0.25 * bank]]) {
      const rx = this.x - ax * s * 0.05, ry = this.y - ay * s * 0.05;
      const mx = rx + px * side * s * 0.30 * scale - ax * s * 0.12;
      const my = ry + py * side * s * 0.30 * scale - ay * s * 0.12;
      const tx = rx + px * side * s * 0.52 * scale - ax * s * 0.40;
      const ty = ry + py * side * s * 0.52 * scale - ay * s * 0.40;
      ctx.beginPath();
      ctx.moveTo(rx, ry); ctx.lineTo(mx, my); ctx.lineTo(tx, ty);
      ctx.stroke();
    }
    if (this.paint) {
      ctx.fillStyle = '#ff7a1a';
      ctx.beginPath();
      ctx.arc(this.x + this.paint.ox, this.y + this.paint.oy, s * 0.3, 0, 7);
      ctx.fill();
    }
  }
}

// ---- firing ----------------------------------------------------------------

function fireAt(ax, ay) {
  if (reloadT > 0) return;
  shots++;
  ammo--;
  const gun = { x: W * 0.5, y: H + 4 };
  // marker dispersion: a Gaussian spread that grows with range. "Range" ~ how far
  // the aim point is up the frame (and small swifts are farther) — same flavour as
  // the simulator's size-based error budget.
  const dist = Math.hypot(ax - gun.x, ay - gun.y);
  const sigma = 7 * DPR + 0.05 * dist;
  const ix = ax + gauss() * sigma;
  const iy = ay + gauss() * sigma;
  tracers.push({ x0: gun.x, y0: gun.y, x: ix, y: iy, born: performance.now() });

  let hit = false;
  if (DETMODE) {
    // hit-test against the swifts OUR detector found this frame
    let best = null, bd = 1e9;
    for (const t of detTargets) {
      const dd = Math.hypot(t.cx - ix, t.cy - iy);
      if (dd < t.r * 1.25 && dd < bd) { bd = dd; best = t; }
    }
    if (best) { taggedIds.set(best.id, performance.now()); hit = true; }
  } else {
    // nearest sprite swift to the impact, within its body
    let tagged = null, bestD = 1e9;
    for (const sw of swifts) {
      if (sw.paint) continue;
      const dd = Math.hypot(sw.x - ix, sw.y - iy);
      if (dd < sw.size * 1.15 && dd < bestD) { bestD = dd; tagged = sw; }
    }
    if (tagged) { tagged.paint = { ox: ix - tagged.x, oy: iy - tagged.y }; tagged.flut = 0.6; hit = true; }
  }
  if (hit) {
    hits++; combo++; bestCombo = Math.max(bestCombo, combo); score += 10 * combo;
    if (navigator.vibrate) navigator.vibrate(30);
  } else {
    combo = 0;
    skySplats.push({ x: ix, y: iy, r: 5 * DPR, born: performance.now() });
  }
  if (ammo <= 0) { reloadT = 1.4; ammo = 0; }
}

function onTap(e) {
  if (!started) return;
  e.preventDefault();
  const t = (e.touches && e.touches[0]) || e;
  const x = (t.clientX) * DPR, y = (t.clientY) * DPR;
  fireAt(x, y);
}
cv.addEventListener('pointerdown', onTap, { passive: false });

// ---- render ----------------------------------------------------------------

function drawBackground() {
  if (useCam && video.readyState >= 2) {
    const vw = video.videoWidth, vh = video.videoHeight;
    const scale = Math.max(W / vw, H / vh);
    const dw = vw * scale, dh = vh * scale;
    const dx = (W - dw) / 2, dy = (H - dh) / 2;
    vfit = { scale, dx, dy };          // remember the cover transform for box mapping
    ctx.drawImage(video, dx, dy, dw, dh);
  } else {
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, '#4a78b0'); g.addColorStop(1, '#bcd6ea');
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = 'rgba(255,255,255,0.5)';
    for (const c of clouds) {
      ctx.beginPath();
      ctx.ellipse(c.x * W, c.y * H, c.r * DPR, c.r * 0.5 * DPR, 0, 0, 7);
      ctx.fill();
    }
  }
}

function drawHUD() {
  ctx.save();
  ctx.font = `${18 * DPR}px -apple-system,Segoe UI,Roboto,sans-serif`;
  ctx.textBaseline = 'top';
  const acc = shots ? Math.round((hits / shots) * 100) : 0;
  const line = (s, x, y, col) => {
    ctx.lineWidth = 4 * DPR; ctx.strokeStyle = 'rgba(0,0,0,0.6)'; ctx.strokeText(s, x, y);
    ctx.fillStyle = col || '#fff'; ctx.fillText(s, x, y);
  };
  line(`💦 ${score}   точность ${acc}%   комбо x${combo}`, 12 * DPR, 12 * DPR);
  if (DETMODE) {
    ctx.font = `${12 * DPR}px -apple-system,Segoe UI,Roboto,sans-serif`;
    line('цели: MOG2 + трекер (наша детекция)', 12 * DPR, 84 * DPR, '#39d353');
    ctx.font = `${18 * DPR}px -apple-system,Segoe UI,Roboto,sans-serif`;
  }
  // ammo dots
  const ay = 40 * DPR;
  for (let i = 0; i < maxAmmo; i++) {
    ctx.fillStyle = i < ammo ? '#39d353' : 'rgba(255,255,255,0.25)';
    ctx.beginPath(); ctx.arc((14 + i * 12) * DPR, ay + 6 * DPR, 4 * DPR, 0, 7); ctx.fill();
  }
  if (reloadT > 0) line('перезарядка…', 12 * DPR, 58 * DPR, '#ffd23f');
  // centre reticle
  ctx.strokeStyle = 'rgba(255,255,255,0.5)'; ctx.lineWidth = 2 * DPR;
  ctx.beginPath();
  ctx.arc(W / 2, H / 2, 16 * DPR, 0, 7); ctx.moveTo(W / 2 - 24 * DPR, H / 2);
  ctx.lineTo(W / 2 + 24 * DPR, H / 2); ctx.moveTo(W / 2, H / 2 - 24 * DPR);
  ctx.lineTo(W / 2, H / 2 + 24 * DPR); ctx.stroke();
  ctx.restore();
}

function loop(ts) {
  const dt = Math.min((ts - last) / 1000, 0.05);
  last = ts;

  if (reloadT > 0) { reloadT -= dt; if (reloadT <= 0) ammo = maxAmmo; }
  if (!DETMODE) {
    spawnT -= dt;
    if (spawnT <= 0 && swifts.length < 7) { swifts.push(new Swift()); spawnT = 0.6 + Math.random() * 1.1; }
    for (const sw of swifts) sw.update(dt);
    swifts = swifts.filter(s => !s.off());
  }

  drawBackground();

  const now = performance.now();

  // detection mode: draw OUR detector's boxes + IDs, and make them the targets
  detTargets = [];
  if (DETMODE && trk) {
    const idx = Math.min(trk.n_frames - 1, Math.max(0, Math.floor(video.currentTime * trk.fps)));
    ctx.font = `${12 * DPR}px monospace`;
    for (const b of (trk.frames[idx] || [])) {
      const cx = vfit.dx + (b.x + b.w / 2) * vfit.scale;
      const cy = vfit.dy + (b.y + b.h / 2) * vfit.scale;
      const bw = b.w * vfit.scale, bh = b.h * vfit.scale;
      const r = Math.max(bw, bh) / 2;
      detTargets.push({ id: b.id, cx, cy, r });
      const isTag = (now - (taggedIds.get(b.id) || -1e9)) < 700;
      ctx.strokeStyle = isTag ? '#ff7a1a' : 'rgba(57,211,83,0.95)';
      ctx.lineWidth = 2 * DPR;
      ctx.strokeRect(cx - bw / 2, cy - bh / 2, Math.max(bw, 6 * DPR), Math.max(bh, 6 * DPR));
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fillText('#' + b.id, cx - bw / 2, cy - bh / 2 - 4 * DPR);
      if (isTag) {
        ctx.fillStyle = '#ff7a1a';
        ctx.beginPath(); ctx.arc(cx, cy, Math.max(r * 0.5, 5 * DPR), 0, 7); ctx.fill();
      }
    }
  }

  // tracers (paint balls in flight)
  for (const tr of tracers) {
    const f = Math.min((now - tr.born) / 120, 1);
    const x = tr.x0 + (tr.x - tr.x0) * f, y = tr.y0 + (tr.y - tr.y0) * f;
    ctx.fillStyle = '#ffd23f';
    ctx.beginPath(); ctx.arc(x, y, 4 * DPR, 0, 7); ctx.fill();
  }
  tracers = tracers.filter(tr => now - tr.born < 160);

  for (const sw of swifts) sw.draw();

  // sky paint splats (fade)
  for (const sp of skySplats) {
    const age = (now - sp.born) / 1000;
    ctx.fillStyle = `rgba(255,122,26,${Math.max(0, 0.8 - age * 0.35)})`;
    ctx.beginPath(); ctx.arc(sp.x, sp.y, sp.r + age * 3 * DPR, 0, 7); ctx.fill();
  }
  skySplats = skySplats.filter(sp => now - sp.born < 2400);

  drawHUD();
  requestAnimationFrame(loop);
}
