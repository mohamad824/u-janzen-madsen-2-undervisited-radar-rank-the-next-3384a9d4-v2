// SPDX-License-Identifier: MIT
// Undervisited Radar v2d: rank eligible games by breakout likelihood.
// Reads one snapshot JSON from the input dir, writes {"ranked":[...]}.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, isAbsolute } from "node:path";

function pickDir(cands: (string | undefined)[], fallback: string): string {
  for (const c of cands) {
    if (c && isAbsolute(c)) return c;
  }
  return fallback;
}

function main(): void {
  const inDir = pickDir(
    [process.env.MAKEFUN_INPUT_DIR, process.env.INPUT_DIR],
    "/input"
  );
  const outDir = pickDir(
    [process.env.MAKEFUN_OUTPUT_DIR, process.env.OUTPUT_DIR],
    "/output"
  );
  const files = readdirSync(inDir).filter((f) => f.endsWith(".in"));
  if (files.length === 0) return;
  const name = files[0];
  const id = name.slice(0, -3);
  const snap = JSON.parse(readFileSync(join(inDir, name), "utf8"));
  const games: any[] = Array.isArray(snap.games) ? snap.games : [];
  const scored: { id: string; s: number }[] = [];
  for (const g of games) {
    if (!g || typeof g.id !== "string") continue;
    const visits = Number(g.visits) || 0;
    if (visits >= 25000) continue;
    const d: number[] = Array.isArray(g.daily_visits)
      ? g.daily_visits.map((x: any) => Number(x) || 0)
      : [];
    const n = d.length;
    const recent = n >= 3 ? (d[n - 1] + d[n - 2] + d[n - 3]) / 3 : visits / 14;
    const early =
      n >= 6 ? (d[n - 6] + d[n - 5] + d[n - 4]) / 3 + 1 : recent + 1;
    const growth = recent / early;
    const need = Math.max(1, 100000 - visits);
    const proj = (recent * 30) / need;
    scored.push({ id: g.id, s: proj * Math.pow(Math.max(growth, 0.05), 2) });
  }
  scored.sort((a, b) => b.s - a.s || (a.id < b.id ? -1 : 1));
  const ranked = scored.slice(0, 5).map((x) => x.id);
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, id + ".out"), JSON.stringify({ ranked }));
}

try {
  main();
} catch {
  try {
    const outDir = pickDir(
      [process.env.MAKEFUN_OUTPUT_DIR, process.env.OUTPUT_DIR],
      "/output"
    );
    const inDir = pickDir(
      [process.env.MAKEFUN_INPUT_DIR, process.env.INPUT_DIR],
      "/input"
    );
    const files = readdirSync(inDir).filter((f) => f.endsWith(".in"));
    if (files.length > 0) {
      mkdirSync(outDir, { recursive: true });
      writeFileSync(
        join(outDir, files[0].slice(0, -3) + ".out"),
        JSON.stringify({ ranked: [] })
      );
    }
  } catch {}
}
