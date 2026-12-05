// Undervisited Radar: rank eligible Roblox games by breakout probability.
// A small gradient-boosted tree ensemble scores each eligible game from
// robust trend, level, staying-power and snapshot-drift features. A seeded
// Monte Carlo over week kinds then picks the list length that maximises
// expected points. Deterministic: no wall clock, fixed RNG seed.
import * as fs from "node:fs";
import * as path from "node:path";

// ---------- model parameters (replaced by trained values) ----------
const DRIFT_MU = [0.9486, 1.0337, 1.2428, 0.8683]; // quiet, normal, viral, empty
const DRIFT_SIGMA = 0.07;
const KIND_PRIOR = [6 / 17, 3 / 17, 6 / 17, 2 / 17];
const PLATT_A = 1.0;
const PLATT_B = 0.0;
const TEMP = 1.8;
// Each model: [baseLogit, trees]; each tree is a node list
// [feature, threshold, left, right, leafValue]; feature -1 marks a leaf.
const MODELS: any[] = [[-3.0, []]];

// ---------- small numeric helpers ----------
function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}
function mean(a: number[]): number {
  if (a.length === 0) return 0;
  let s = 0;
  for (const v of a) s += v;
  return s / a.length;
}
function olsSlope(ys: number[]): number {
  const m = ys.length;
  if (m < 2) return 0;
  const xm = (m - 1) / 2;
  const ym = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - xm) * (ys[i] - ym);
    den += (i - xm) * (i - xm);
  }
  return den === 0 ? 0 : num / den;
}
function theilSen(ys: number[]): number {
  const m = ys.length;
  if (m < 2) return 0;
  const slopes: number[] = [];
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) slopes.push((ys[j] - ys[i]) / (j - i));
  }
  slopes.sort((a, b) => a - b);
  const mid = Math.floor(slopes.length / 2);
  return slopes.length % 2 === 1 ? slopes[mid] : (slopes[mid - 1] + slopes[mid]) / 2;
}
function median(a: number[]): number {
  if (a.length === 0) return 1;
  const s = [...a].sort((x, y) => x - y);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}
function logit(p: number): number {
  const q = clamp(p, 1e-9, 1 - 1e-9);
  return Math.log(q / (1 - q));
}

// ---------- snapshot drift and kind posterior ----------
function snapshotDrift(games: any[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    const d: number[] = g.daily_visits || [];
    if (d.length < 14) continue;
    if (g.visits < 25000 || g.days_since_release < 14) continue;
    const first = mean(d.slice(0, 7));
    const last = mean(d.slice(d.length - 7));
    ratios.push((last + 1) / (first + 1));
  }
  if (ratios.length === 0) {
    for (const g of games) {
      const d: number[] = g.daily_visits || [];
      if (d.length < 14 || g.days_since_release < 14) continue;
      const first = mean(d.slice(0, 7));
      const last = mean(d.slice(d.length - 7));
      ratios.push((last + 1) / (first + 1));
    }
  }
  return ratios.length === 0 ? 1 : median(ratios);
}
function kindPosterior(drift: number): number[] {
  const ld = Math.log(Math.max(drift, 1e-6));
  const w: number[] = [];
  let tot = 0;
  for (let k = 0; k < 4; k++) {
    const z = (ld - Math.log(DRIFT_MU[k])) / DRIFT_SIGMA;
    const v = KIND_PRIOR[k] * Math.exp(-0.5 * z * z);
    w.push(v);
    tot += v;
  }
  return w.map((v) => v / tot);
}

// ---------- per-game features ----------
function baseFeatures(g: any, drift: number, post: number[]): number[] {
  const visits = g.visits || 0;
  const favorites = g.favorites || 0;
  const sess = g.avg_session_min || 0;
  const age = Math.max(g.days_since_release || 1, 1);
  const daily: number[] = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const n = daily.length;
  const start = age < n ? n - age : 0;
  const alive = daily.slice(start);
  const m = Math.max(alive.length, 1);
  const a = alive.length === 0 ? [0] : alive;
  const logs = a.map((v) => Math.log(v + 1));
  const lastK = (k: number) => a.slice(Math.max(0, m - k));
  const meanLast7 = mean(lastK(7));
  const meanLast3 = mean(lastK(3));
  const meanLast4 = mean(lastK(4));
  const last = a[m - 1];
  const sumAlive = a.reduce((s, v) => s + v, 0);
  const maxDay = Math.max(...a);
  const peakIdx = a.indexOf(maxDay);
  const half = Math.ceil(m / 2);
  const firstHalf = a.slice(0, half);
  const secondHalf = a.slice(half);
  const slopeAll = olsSlope(logs);
  const slope7 = olsSlope(logs.slice(Math.max(0, m - 7)));
  const slope4 = olsSlope(logs.slice(Math.max(0, m - 4)));
  const slope3 = olsSlope(logs.slice(Math.max(0, m - 3)));
  const slopeFirst = olsSlope(logs.slice(0, half));
  const slopeSecond = olsSlope(logs.slice(half));
  const slopeTS = theilSen(logs);
  const slopeMin = Math.min(slopeFirst, slopeSecond, slope7, slope4);
  const slopeMax = Math.max(slopeFirst, slopeSecond, slope7, slope4);
  const prev4 = a.slice(Math.max(0, m - 7), Math.max(0, m - 3));
  const prevWin = a.slice(Math.max(0, m - 8), Math.max(0, m - 4));
  const need = Math.max((100000 - visits) / 30, 1);
  const favShare = favorites / Math.max(visits, 1);
  const young = age <= 14 ? 1 : 0;
  const sCap = clamp(slopeAll, -0.1, 0.3);
  let geo = 0;
  for (let k = 1; k <= 30; k++) geo += Math.exp(sCap * k);
  const proj = visits + meanLast3 * geo;
  const reqSlope = Math.log(need / Math.max(meanLast3, 1)) / 15;
  let decay = 0;
  if (peakIdx < m - 1) decay = Math.log((mean(a.slice(peakIdx + 1)) + 1) / (maxDay + 1));
  const meanAlive = mean(a);
  let varSum = 0;
  for (const v of a) varSum += (v - meanAlive) * (v - meanAlive);
  const cv = meanAlive > 0 ? Math.sqrt(varSum / m) / meanAlive : 0;
  let ups = 0;
  for (let i = 1; i < m; i++) if (a[i] > a[i - 1]) ups++;
  const upFrac = m > 1 ? ups / (m - 1) : 0;
  const zerosFrac = a.filter((v) => v === 0).length / m;
  const ratio7Need = meanLast7 / need;
  const ratio3Need = meanLast3 / need;
  const logProjRatio = Math.log(Math.max(proj, 1) / 100000);
  const f: number[] = new Array(64).fill(0);
  f[0] = Math.log(visits + 1);
  f[1] = favShare;
  f[2] = Math.log(favorites + 1);
  f[3] = sess;
  f[4] = Math.log(age);
  f[5] = age;
  f[6] = young;
  f[7] = Math.log(need);
  f[8] = Math.log(meanLast7 + 1);
  f[9] = Math.log(meanLast3 + 1);
  f[10] = Math.log(last + 1);
  f[11] = ratio7Need;
  f[12] = ratio3Need;
  f[13] = slopeAll;
  f[14] = slope7;
  f[15] = slope4;
  f[16] = slopeTS;
  f[17] = slopeMin;
  f[18] = slopeMax;
  f[19] = slopeFirst;
  f[20] = slopeSecond;
  f[21] = Math.log((mean(secondHalf) + 1) / (mean(firstHalf) + 1));
  f[22] = Math.log((meanLast3 + 1) / (mean(prev4) + 1));
  f[23] = Math.log((meanLast4 + 1) / ((prevWin.length ? mean(prevWin) : mean(firstHalf)) + 1));
  f[24] = decay;
  f[25] = sumAlive > 0 ? maxDay / sumAlive : 0;
  f[26] = m > 1 ? peakIdx / (m - 1) : 1;
  f[27] = cv;
  f[28] = logProjRatio;
  f[29] = Math.log(Math.max(visits + meanLast7 * 30, 1) / 100000);
  f[30] = slopeAll - reqSlope;
  f[31] = Math.log(meanLast7 + 1) - Math.log(need);
  f[32] = young * slope7;
  f[33] = young * ratio3Need;
  f[34] = slopeAll * (age <= 14 ? 1 : age <= 60 ? 0.5 : 0.2);
  f[35] = lastK(7).reduce((s, v) => s + v, 0) / Math.max(visits, 1);
  f[36] = zerosFrac;
  f[37] = Math.min(...lastK(7));
  f[38] = slope4 - slope7;
  f[39] = upFrac;
  f[40] = sess * favShare;
  f[41] = Math.log(favorites / age + 1);
  f[42] = Math.log(visits / age + 1);
  f[43] = last / (maxDay + 1);
  f[44] = (maxDay - last) / (maxDay + 1);
  f[45] = Math.log(meanLast3 + 1) - Math.log(mean(a.slice(0, 3)) + 1);
  f[46] = drift;
  f[47] = post[0];
  f[48] = post[1];
  f[49] = post[2];
  f[50] = post[3];
  f[51] = drift * slopeAll;
  f[52] = drift * ratio7Need;
  f[61] = Math.log(sumAlive + 1);
  f[62] = Math.log(meanAlive + 1);
  f[63] = slope3;
  return f;
}

function addPercentiles(rows: { f: number[] }[], eligibleIdx: number[]): void {
  const pairs: [number, number][] = [
    [53, 13], [54, 17], [55, 12], [56, 28], [57, 1], [58, 3], [59, 8], [60, 16],
  ];
  const nE = eligibleIdx.length;
  for (const [dst, src] of pairs) {
    for (const i of eligibleIdx) {
      const v = rows[i].f[src];
      let less = 0;
      let eq = 0;
      for (const j of eligibleIdx) {
        if (rows[j].f[src] < v) less++;
        else if (rows[j].f[src] === v) eq++;
      }
      rows[i].f[dst] = nE === 0 ? 0 : (less + 0.5 * eq) / nE;
    }
  }
}

// ---------- tree ensemble inference ----------
function treeValue(nodes: any[], f: number[]): number {
  let i = 0;
  for (let guard = 0; guard < 64; guard++) {
    const node = nodes[i];
    if (node[0] < 0) return node[4];
    i = f[node[0]] <= node[1] ? node[2] : node[3];
  }
  return 0;
}
function modelProb(f: number[]): number {
  let sum = 0;
  for (const model of MODELS) {
    let raw = model[0];
    for (const tree of model[1]) raw += treeValue(tree, f);
    sum += sigmoid(raw);
  }
  const avg = sum / MODELS.length;
  return sigmoid((PLATT_A * logit(avg) + PLATT_B) / TEMP);
}

// ---------- seeded Monte Carlo pick policy ----------
function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}
const WGT: number[] = [];
for (let i = 1; i <= 10; i++) WGT.push(1 / Math.log2(i + 1));
const CUMW: number[] = [0];
for (let i = 0; i < 10; i++) CUMW.push(CUMW[i] + WGT[i]);

function chooseCount(probs: number[], post: number[]): number {
  const n = probs.length;
  if (n === 0) return 0;
  const maxK = Math.min(10, n);
  const odds = probs.map((p) => {
    const q = clamp(p, 1e-6, 0.999);
    return q / (1 - q);
  });
  const ev = new Array(11).fill(0);
  const rand = mulberry32(1234567);
  const NS = 8000;
  const cumPost = [post[0], post[0] + post[1], post[0] + post[1] + post[2], 1];
  const keys = new Float64Array(n);
  const order = new Int32Array(n);
  for (let s = 0; s < NS; s++) {
    const u = rand();
    const kind = u < cumPost[0] ? 0 : u < cumPost[1] ? 1 : u < cumPost[2] ? 2 : 3;
    if (kind === 3) {
      ev[0] += 5;
      continue;
    }
    let B = kind === 0 ? 2 + Math.floor(rand() * 3) : kind === 1 ? 4 + Math.floor(rand() * 5) : 11 + Math.floor(rand() * 8);
    if (B > n) B = n;
    for (let i = 0; i < n; i++) {
      keys[i] = Math.pow(rand(), 1 / odds[i]);
      order[i] = i;
    }
    const idx = Array.from(order);
    idx.sort((x, y) => keys[y] - keys[x]);
    const inSet = new Set(idx.slice(0, B));
    let cum = 0;
    for (let k = 1; k <= maxK; k++) {
      if (inSet.has(k - 1)) cum += WGT[k - 1];
      const denom = CUMW[Math.max(k, Math.min(B, 10))];
      const score = cum / denom;
      ev[k] += 2 * ((score >= 0.2 ? 1 : 0) + (score >= 0.4 ? 1 : 0) + (score >= 0.6 ? 1 : 0));
    }
  }
  for (let k = 0; k <= 10; k++) ev[k] /= NS;
  let bestK = 0;
  let bestEv = ev[0];
  for (let k = 1; k <= maxK; k++) {
    if (ev[k] > bestEv) {
      bestEv = ev[k];
      bestK = k;
    }
  }
  if (bestK === 0 && probs[0] >= 0.55) bestK = 1;
  return bestK;
}

// ---------- io ----------
function pickDir(makefunKey: string, plainKey: string, fallback: string): string {
  for (const key of [makefunKey, plainKey]) {
    const v = process.env[key];
    if (v && path.isAbsolute(v)) return v;
  }
  return fallback;
}
function main(): void {
  const inDir = pickDir("MAKEFUN_INPUT_DIR", "INPUT_DIR", "/input");
  const outDir = pickDir("MAKEFUN_OUTPUT_DIR", "OUTPUT_DIR", "/output");
  const files = fs.readdirSync(inDir).filter((x) => x.endsWith(".in")).sort();
  if (files.length === 0) return;
  const caseId = files[0].slice(0, -3);
  const data = JSON.parse(fs.readFileSync(path.join(inDir, files[0]), "utf8"));
  const games: any[] = data.games || [];
  const drift = snapshotDrift(games);
  const post = kindPosterior(drift);
  const rows = games.map((g) => ({ id: String(g.id), eligible: (g.visits || 0) < 25000, f: baseFeatures(g, drift, post), p: 0 }));
  const eligibleIdx = rows.map((r, i) => (r.eligible ? i : -1)).filter((i) => i >= 0);
  addPercentiles(rows, eligibleIdx);
  const elig = eligibleIdx.map((i) => rows[i]);
  for (const r of elig) r.p = modelProb(r.f);
  elig.sort((x, y) => (y.p - x.p) || (x.id < y.id ? -1 : 1));
  const k = chooseCount(elig.map((r) => r.p), post);
  const ranked = elig.slice(0, k).map((r) => r.id);
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, caseId + ".out"), JSON.stringify({ ranked }));
}
main();
