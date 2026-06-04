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
  last = performance.now();
  requestAnimationFrame(loop);
}
document.getElementById('go').addEventListener('click', startGame);

// ---- swift -----------------------------------------------------------------

class Swift {
  constructor() {
    const fromLeft = Math.random() < 0.5;
    this.dir = fromLeft ? 1 : -1;
    this.x = fromLeft ? -60 : W + 60;
    this.base = H * (0.12 + Math.random() * 0.5);
    this.y = this.base;
    this.spd = (1.2 + Math.random() * 1.8) * DPR * this.dir;
    this.amp = (16 + Math.random() * 60) * DPR;
    this.f = 1.5 + Math.random() * 2.5;
    this.size = (12 + Math.random() * 16) * DPR;   // bigger = nearer = easier
    this.t = Math.random() * 10;
    this.flut = 0;
    this.paint = null;       // {ox, oy} paint dot offset once tagged
    this.wing = 0;
  }
  update(dt) {
    this.t += dt;
    this.x += this.spd * (this.flut > 0 ? 2.4 : 1);
    this.base += Math.sin(this.t * 0.4) * 0.7 * DPR;
    this.y = this.base + Math.sin(this.t * this.f) * this.amp
      + Math.sin(this.t * 2.3) * 8 * DPR;
    if (this.flut > 0) this.flut -= dt;
    this.wing = Math.sin(this.t * 16);
  }
  off() { return this.x < -90 || this.x > W + 90; }
  draw() {
    const s = this.size, d = this.dir;
    ctx.save();
    ctx.translate(this.x, this.y);
    ctx.scale(d, 1);
    ctx.fillStyle = 'rgba(25,25,30,0.92)';
    // body
    ctx.beginPath();
    ctx.ellipse(0, 0, s * 0.5, s * 0.22, 0, 0, 7);
    ctx.fill();
    // scythe wings (sweep changes with the wingbeat)
    const sweep = 0.5 + 0.35 * this.wing;
    ctx.beginPath();
    ctx.moveTo(-s * 0.1, -s * 0.05);
    ctx.quadraticCurveTo(-s * 0.5, -s * sweep, -s * 1.0, -s * 0.15);
    ctx.quadraticCurveTo(-s * 0.5, -s * 0.1, -s * 0.1, s * 0.05);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(-s * 0.1, s * 0.02);
    ctx.quadraticCurveTo(-s * 0.45, s * sweep * 0.8, -s * 0.95, s * 0.2);
    ctx.quadraticCurveTo(-s * 0.45, s * 0.12, -s * 0.1, -s * 0.02);
    ctx.fill();
    ctx.restore();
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

  // nearest swift to the impact, within its body
  let tagged = null, bestD = 1e9;
  for (const sw of swifts) {
    if (sw.paint) continue;
    const dd = Math.hypot(sw.x - ix, sw.y - iy);
    if (dd < sw.size * 1.15 && dd < bestD) { bestD = dd; tagged = sw; }
  }
  if (tagged) {
    tagged.paint = { ox: ix - tagged.x, oy: iy - tagged.y };
    tagged.flut = 0.6;
    hits++;
    combo++;
    bestCombo = Math.max(bestCombo, combo);
    score += 10 * combo;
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
    ctx.drawImage(video, (W - dw) / 2, (H - dh) / 2, dw, dh);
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
  spawnT -= dt;
  if (spawnT <= 0 && swifts.length < 7) { swifts.push(new Swift()); spawnT = 0.6 + Math.random() * 1.1; }
  for (const sw of swifts) sw.update(dt);
  swifts = swifts.filter(s => !s.off());

  drawBackground();

  // tracers (paint balls in flight)
  const now = performance.now();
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
