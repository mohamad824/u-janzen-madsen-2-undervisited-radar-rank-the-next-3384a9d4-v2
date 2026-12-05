import * as fs from "node:fs";
import * as path from "node:path";

function dirOf(envName: string, fallback: string): string {
  const v = process.env[envName];
  return v && path.isAbsolute(v) ? v : fallback;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function num(x: any, dflt: number): number {
  const n = typeof x === "number" ? x : Number(x);
  return Number.isFinite(n) ? n : dflt;
}

function tsSlope(active: number[]): number {
  const n = active.length;
  if (n < 2) return 0;
  const y = active.map((d) => Math.log(Math.max(0, d) + 1));
  const slopes: number[] = [];
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) slopes.push((y[j] - y[i]) / (j - i));
  return Math.max(-0.4, Math.min(0.5, median(slopes)));
}

function despiked(active: number[]): number[] {
  const n = active.length;
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - 1);
    const hi = Math.min(n - 1, i + 1);
    out.push(Math.min(active[i], median(active.slice(lo, hi + 1))));
  }
  return out;
}

function slopeMin(active: number[]): number {
  return active.length < 3 ? tsSlope(active) : tsSlope(despiked(active));
}

function project30(level: number, slope: number): number {
  let total = 0;
  let cur = level;
  for (let t = 0; t < 30; t++) {
    const eff = t < 12 ? slope : slope * Math.max(0, 1 - (t - 12) / 18);
    cur *= Math.exp(eff);
    total += cur;
  }
  return total;
}

type G = {
  id: string; visits: number; fav: number; sess: number; age: number;
  active: number[]; score: number;
};

function activeOf(g: any): { active: number[]; age: number } {
  const daily: number[] = Array.isArray(g.daily_visits)
    ? g.daily_visits.map((d: any) => Math.max(0, num(d, 0)))
    : [];
  const age = Math.max(1, Math.floor(num(g.days_since_release, daily.length || 1)));
  const take = Math.min(age, daily.length);
  return { active: take > 0 ? daily.slice(daily.length - take) : [], age };
}

function driftOf(games: any[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    if (!g || typeof g !== "object") continue;
    const { active, age } = activeOf(g);
    if (age >= 14 && active.length >= 14) {
      const w1 = active.slice(0, 7).reduce((a, b) => a + b, 0);
      const w2 = active.slice(7, 14).reduce((a, b) => a + b, 0);
      if (w1 > 20) ratios.push(w2 / w1);
    }
  }
  return ratios.length ? median(ratios) : 1;
}

// Week-kind posterior from drift (means fitted on the 12 practice snapshots).
const MUS: Record<string, number> = { quiet: 0.9486, normal: 1.0337, viral: 1.2428, empty: 0.8683 };
function kindPosterior(drift: number): Record<string, number> {
  const sigma = 0.035;
  const ex: Record<string, number> = {};
  let mx = -Infinity;
  const ll: Record<string, number> = {};
  for (const k of Object.keys(MUS)) {
    ll[k] = -0.5 * Math.pow((drift - MUS[k]) / sigma, 2);
    if (ll[k] > mx) mx = ll[k];
  }
  let s = 0;
  for (const k of Object.keys(MUS)) { ex[k] = Math.exp(ll[k] - mx); s += ex[k]; }
  for (const k of Object.keys(MUS)) ex[k] /= s;
  return ex;
}

function scoreGame(g: G, drift: number): number {
  const act = g.active;
  const n = act.length;
  const level = median(act.slice(-3));
  const slope = tsSlope(act);
  const smin = slopeMin(act);
  const slopeRecent = n >= 2 ? tsSlope(act.slice(-7)) : 0;
  const blend = 0.55 * slope + 0.45 * smin;
  const reach = Math.min(5, (g.visits + project30(level, blend)) / 100000);
  const reachMin = Math.min(5, (g.visits + project30(level, smin)) / 100000);
  const favShare = g.visits > 0 ? Math.min(0.6, g.fav / g.visits) : 0;
  const need30 = Math.max(1, 100000 - g.visits);
  const multNeeded = level > 0 ? need30 / (30 * level) : 99;
  const slopeMargin = slope * 15 - Math.log(Math.max(0.05, Math.min(99, multNeeded)));
  const young = g.age <= 7 ? 1 : 0;
  const lvlneed = level > 0 ? Math.min(3, level / (need30 / 30)) : 0;
  let z = -3.6
    + 2.4 * reach
    + 1.0 * reachMin
    + 5.0 * slope
    + 2.0 * smin
    + 1.5 * slopeRecent
    + 0.35 * slopeMargin
    + 0.045 * g.sess
    + 3.2 * favShare
    + 0.9 * lvlneed
    + young * (0.06 * g.sess + 2.0 * slope)
    + 1.2 * (drift - 1) * (1 + slope * 4);
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  const inDir = dirOf("INPUT_DIR", "/input");
  const outDir = dirOf("OUTPUT_DIR", "/output");
  let files: string[] = [];
  try {
    files = fs.readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  } catch {
    files = [];
  }
  fs.mkdirSync(outDir, { recursive: true });

  for (const file of files) {
    const id = file.slice(0, -3);
    let ranked: string[] = [];
    try {
      const data = JSON.parse(fs.readFileSync(path.join(inDir, file), "utf8"));
      const games: any[] = Array.isArray(data?.games) ? data.games : [];
      const drift = driftOf(games);
      const post = kindPosterior(drift);
      const kind = Object.keys(post).reduce((a, b) => (post[a] >= post[b] ? a : b));
      const gs: G[] = [];
      for (const g of games) {
        if (!g || typeof g.id !== "string") continue;
        const visits = num(g.visits, 0);
        if (!(visits < 25000)) continue;
        const { active, age } = activeOf(g);
        const gg: G = {
          id: g.id, visits, fav: Math.max(0, num(g.favorites, 0)),
          sess: Math.max(0, num(g.avg_session_min, 0)), age, active, score: 0,
        };
        gg.score = scoreGame(gg, drift);
        gs.push(gg);
      }
      gs.sort((a, b) => b.score - a.score);
      const kTable: Record<string, number> = { quiet: 3, normal: 6, viral: 10, empty: 0 };
      let k = kTable[kind] ?? 6;
      if (post.empty > 0.5) k = 0;
      const seen = new Set<string>();
      for (const g of gs) {
        if (ranked.length >= k) break;
        if (seen.has(g.id)) continue;
        seen.add(g.id);
        ranked.push(g.id);
      }
    } catch {
      ranked = [];
    }
    fs.writeFileSync(path.join(outDir, id + ".out"), JSON.stringify({ ranked }));
  }
}

main();
