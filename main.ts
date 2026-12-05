// SPDX-License-Identifier: MIT
// Undervisited Radar v2d: gradient-boosted breakout forecaster.
// Reads one snapshot JSON from the input dir, writes {"ranked":[...]}.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, isAbsolute } from "node:path";

const BASES=[-2.834902,-2.864371,-2.92242,-3.115324,-3.123899,-2.883869];
const STARTS=[0,13,26,39,52,65,78,91,104,117,130,143,156,169,182,195,208,221,234,247,260,273,286,299,312,325,338,351,364,377,390,403,416,429,442,455,468,481,494,507,520,533,546,559,572,585,598,611,624,637,650,663,676,689,702,715,728,741,754,767,780,793,806,819,832,845,858,871,884,897,910,923,936];
const TF=[93,67,81,-1,-1,25,-1,-1,26,73,-1,-1,-1,63,46,-1,-1,26,1,-1,2,-1,51,-1,-1,-1,63,46,39,-1,-1,-1,26,1,-1,43,-1,-1,-1,63,46,10,-1,-1,-1,26,93,-1,61,-1,-1,-1,63,46,-1,2,-1,10,-1,-1,26,52,-1,-1,-1,63,49,-1,40,-1,34,-1,-1,26,26,-1,-1,-1,35,-1,68,2,91,-1,-1,70,21,-1,-1,-1,-1,35,-1,68,2,91,-1,-1,40,-1,57,-1,-1,-1,63,52,-1,10,-1,14,-1,-1,14,53,-1,-1,-1,35,49,-1,40,-1,-1,68,52,-1,40,-1,-1,-1,15,-1,40,72,-1,-1,60,-1,18,-1,74,-1,-1,15,-1,40,-1,63,-1,70,31,-1,-1,23,-1,-1,81,10,-1,82,94,-1,-1,26,-1,-1,36,-1,-1,63,46,-1,-1,26,52,-1,42,-1,80,-1,-1,-1,63,25,-1,-1,29,53,-1,43,-1,91,-1,-1,-1,63,46,39,-1,-1,-1,29,53,-1,42,-1,-1,-1,63,25,2,-1,-1,-1,26,53,-1,52,-1,-1,-1,63,24,3,-1,-1,94,-1,-1,29,29,-1,-1,-1,63,24,3,-1,-1,94,-1,-1,61,-1,52,-1,-1,10,49,-1,40,-1,-1,68,42,-1,70,-1,-1,-1,33,68,52,-1,57,40,-1,-1,-1,-1,49,-1,-1,10,-1,40,28,-1,-1,52,54,-1,-1,29,-1,-1,15,-1,68,40,-1,31,31,-1,70,-1,-1,-1,-1,93,49,1,-1,-1,40,-1,8,-1,-1,29,-1,-1,93,63,46,-1,-1,42,-1,-1,29,72,-1,-1,-1,63,21,39,-1,-1,-1,29,52,-1,26,-1,-1,-1,63,21,2,-1,-1,-1,29,1,74,-1,-1,-1,-1,63,24,-1,94,-1,-1,29,53,-1,43,-1,-1,-1,63,24,-1,94,-1,-1,29,80,-1,53,-1,-1,-1,63,24,-1,74,94,-1,-1,-1,29,52,-1,-1,-1,10,49,-1,-1,68,42,-1,18,93,-1,-1,-1,-1,93,25,-1,-1,28,-1,70,42,-1,-1,63,-1,-1,10,81,49,-1,-1,1,-1,-1,14,42,-1,-1,-1,93,25,-1,-1,28,-1,2,-1,54,29,-1,-1,-1,35,49,-1,-1,68,2,91,-1,-1,40,-1,-1,-1,15,-1,40,83,-1,-1,60,-1,18,-1,94,-1,-1,93,47,-1,63,-1,52,-1,-1,29,54,-1,-1,-1,63,25,-1,-1,28,-1,2,74,-1,-1,94,-1,-1,63,47,-1,-1,26,1,-1,82,-1,2,-1,-1,-1,93,49,11,-1,-1,40,-1,85,-1,-1,61,-1,-1,63,46,40,-1,-1,37,-1,-1,26,1,-1,-1,-1,10,-1,68,2,-1,42,-1,79,53,-1,-1,-1,-1,93,25,-1,-1,68,2,-1,54,29,-1,-1,-1,-1,63,29,39,85,-1,70,-1,-1,-1,-1,28,-1,-1,10,49,-1,40,-1,-1,77,10,-1,-1,29,-1,-1,10,49,-1,40,-1,-1,68,2,-1,40,-1,-1,-1,15,-1,68,41,16,-1,-1,18,48,-1,-1,-1,-1,15,-1,68,2,-1,40,-1,67,-1,77,-1,-1,-1,81,10,-1,82,94,-1,-1,28,-1,-1,94,-1,-1,93,10,-1,94,86,-1,-1,43,-1,-1,26,-1,-1,63,24,-1,94,-1,-1,81,15,-1,-1,26,-1,-1,81,79,85,-1,52,-1,-1,-1,73,49,-1,-1,-1,10,40,-1,62,-1,28,-1,-1,82,-1,68,-1,-1,10,-1,68,42,84,-1,-1,57,2,-1,-1,-1,-1,57,-1,68,40,-1,52,-1,26,-1,86,-1,-1,-1,57,-1,68,40,-1,52,-1,57,26,-1,-1,-1,-1,57,-1,68,41,93,-1,-1,57,-1,65,-1,-1,-1,57,-1,68,93,42,-1,80,-1,-1,57,-1,-1,-1,81,79,85,-1,-1,-1,36,94,75,-1,-1,-1,-1,41,15,-1,-1,15,-1,14,21,-1,-1,60,-1,-1,93,67,-1,31,-1,3,-1,-1,26,72,-1,-1,-1,63,46,-1,-1,29,2,91,-1,-1,94,-1,-1,-1,63,24,-1,94,-1,-1,29,52,-1,80,-1,-1,-1,63,25,-1,40,-1,-1,29,53,-1,43,-1,-1,-1,63,24,-1,94,-1,-1,29,93,-1,61,-1,-1,-1,63,46,-1,2,-1,-1,29,2,20,-1,-1,-1,-1,10,49,-1,40,-1,-1,68,2,-1,70,-1,-1,-1,10,81,-1,31,-1,-1,14,42,-1,24,-1,-1,-1,10,49,-1,40,-1,-1,68,42,-1,18,-1,-1,-1,35,49,-1,40,-1,-1,68,2,91,-1,-1,-1,-1,35,49,-1,37,-1,-1,68,52,-1,57,-1,-1,-1,15,-1,77,52,-1,85,-1,-1,23,29,-1,-1,-1];
const TT=[607,3251,13,0,0,1345,0,0,1958,167,0,0,0,945,-72,0,0,1958,4564,0,32,0,175,0,0,0,945,-45,-27,0,0,0,1958,4564,0,4,0,0,0,932,-45,5182,0,0,0,1958,36,0,519,0,0,0,932,-45,0,117,0,5236,0,0,1958,375,0,0,0,932,16850,0,1115,0,4239,0,0,1958,186,0,0,0,-2559,0,430,46,37,0,0,-168,-1,0,0,0,0,-2559,0,430,46,37,0,0,892,0,7944,0,0,0,945,2127,0,5268,0,5979,0,0,7325,913,0,0,0,-2559,16850,0,1207,0,0,430,385,0,892,0,0,0,4723,0,1015,-1579,0,0,824,0,-10,0,-310,0,0,4723,0,1015,0,-55,0,-168,75,0,0,1019,0,0,9,6532,0,183,-1747,0,0,1954,0,0,167,0,0,940,-72,0,0,1954,377,0,-7,0,231,0,0,0,940,6346,0,0,1029,703,0,4,0,-29,0,0,0,940,-52,-27,0,0,0,1029,703,0,-7,0,0,0,926,4970,117,0,0,0,1954,703,0,377,0,0,0,926,6605,21000,0,0,-1747,0,0,1029,205,0,0,0,940,6605,21000,0,0,-1747,0,0,519,0,377,0,0,5591,16850,0,1115,0,0,397,0,0,-167,0,0,0,5957,430,385,0,7972,898,0,0,0,0,16850,0,0,5268,0,1015,-193,0,0,2138,713,0,0,191,0,0,4732,0,430,1015,0,89,76,0,-167,0,0,0,0,712,16850,5557,0,0,1115,0,7488,0,0,1029,0,0,571,2285,-72,0,0,-7,0,0,1018,-9,0,0,0,949,-1088,-33,0,0,0,1018,380,0,184,0,0,0,932,-1088,37,0,0,0,1018,4564,-310,0,0,0,0,932,6589,0,-1756,0,0,1018,703,0,4,0,0,0,932,6589,0,-1756,0,0,1018,230,0,703,0,0,0,932,6589,0,-223,-1483,0,0,0,1018,380,0,0,0,5609,16850,0,0,396,0,0,33,109,0,0,0,0,60,1375,0,0,-346,0,-167,0,0,0,932,0,0,6545,10,16850,0,0,4605,0,0,7313,0,0,0,0,60,1375,0,0,-423,0,45,0,394,158,0,0,0,-2557,16850,0,0,433,45,35,0,0,892,0,0,0,4727,0,1012,-1336,0,0,825,0,-10,0,-1756,0,0,712,-3068,0,949,0,559,0,0,1029,632,0,0,0,949,6265,0,0,-421,0,45,-178,0,0,-1032,0,0,949,-3068,0,0,1958,4564,0,179,0,32,0,0,0,277,16850,6019,0,0,1118,0,-42,0,0,608,0,0,949,-45,1001,0,0,-7544,0,0,1958,4564,0,0,0,5628,0,392,45,0,0,0,4955,941,0,0,0,0,72,4970,0,0,392,45,0,392,158,0,0,0,0,949,187,-66,-19,0,-170,0,0,0,0,-421,0,0,5628,16850,0,1118,0,0,0,6666,0,0,1029,0,0,5628,16850,0,1118,0,0,392,45,0,892,0,0,0,4732,0,392,0,6117,0,0,-10,-47,0,0,0,0,4732,0,392,28,0,892,0,-122,0,0,0,0,0,9,6545,0,186,-1753,0,0,-310,0,0,-779,0,0,554,6349,0,-1753,-281,0,0,5,0,0,1891,0,0,939,6659,0,-1753,0,0,3,6494,0,0,184,0,0,3,4969,-2,0,755,0,0,0,167,17850,0,0,0,6107,1115,0,4569,0,-373,0,0,212,0,163,0,0,6107,0,389,0,-234,0,0,7948,24,0,0,0,0,6405,0,430,892,0,359,0,184,0,-24,0,0,0,6405,0,430,892,0,359,0,7997,184,0,0,0,0,6405,0,430,0,813,0,0,6555,0,-1,0,0,0,6405,0,430,748,0,0,690,0,0,7997,0,0,0,3,4969,-2,0,0,0,822,-2515,0,0,0,0,0,0,6168,0,0,4290,0,4898,-8,0,0,827,0,0,544,3190,0,562,0,13400,0,0,2020,-13,0,0,0,945,-43,0,0,1036,45,36,0,0,-1022,0,0,0,934,6655,0,-1746,0,0,1036,374,0,230,0,0,0,934,4913,0,1001,0,0,1036,703,0,4,0,0,0,934,6655,0,-1746,0,0,1036,36,0,519,0,0,0,934,-43,0,116,0,0,1036,33,251,0,0,0,0,5591,16850,0,1115,0,0,396,45,0,-167,0,0,0,6548,10,0,283,0,0,7323,0,0,119,0,0,0,5591,16850,0,1115,0,0,396,0,0,32,0,0,0,-2556,16850,0,1207,0,0,433,45,36,0,0,0,0,-2556,16850,0,-10576,0,0,433,384,0,8009,0,0,0,4723,0,0,805,0,-20,0,0,107,174,0,0,0];
const TV=[0,0,0,-78,241,0,-77,817,0,0,70,1322,-98,0,0,445,-79,0,0,50,0,29,0,73,519,-100,0,0,0,437,-77,-79,0,0,43,0,-72,320,-99,0,0,0,-79,328,-78,0,0,-91,0,-39,238,-98,0,0,165,0,-83,0,-87,536,0,0,17,195,-97,0,0,-77,0,-69,0,-74,411,0,0,-31,163,-96,0,-81,0,0,0,-60,159,0,0,-68,892,137,-100,0,-79,0,0,0,-57,139,0,-94,0,163,-105,-100,0,0,-71,0,-92,0,456,37,0,0,62,189,-79,0,0,-89,0,-87,289,0,0,-28,0,-94,116,-99,0,-88,0,0,-96,40,0,-94,0,515,0,185,51,0,-86,0,-42,0,-63,0,0,-76,577,0,-32,110,0,0,-84,0,0,855,-102,0,999,-78,0,192,1404,0,0,450,-79,0,0,70,0,-79,0,7,527,-99,0,0,-76,367,0,0,-90,0,-38,0,-75,337,-99,0,0,0,369,-76,-76,0,0,-89,0,-83,241,-98,0,0,0,-83,101,190,0,0,-90,0,37,211,-97,0,0,0,-92,6,0,295,-89,0,0,-21,161,-96,0,0,0,-91,8,0,235,-87,0,-82,0,5,154,0,0,-91,0,-86,462,0,0,-34,0,421,105,-99,0,0,0,-28,0,0,-88,141,-109,-99,0,-89,85,0,-82,0,0,-87,56,0,0,8,143,0,402,44,0,-88,0,0,-19,0,0,-69,0,719,-55,85,-100,0,0,0,-85,-8,0,-44,0,238,-90,0,121,-89,0,0,0,587,-75,0,-73,777,0,0,57,1478,-98,0,0,0,615,-72,-79,0,0,48,0,59,474,-99,0,0,0,-73,392,-77,0,0,0,226,-99,302,-99,0,0,-77,0,422,-89,0,0,-89,0,-87,239,-98,0,0,-75,0,298,-87,0,0,-56,0,-84,200,-97,0,0,-73,0,0,356,-69,-89,0,0,1,168,-96,0,0,-92,167,0,0,-12,0,0,25,871,120,-100,0,0,-88,93,0,-54,0,0,-67,709,0,-28,125,0,0,0,-83,62,0,-94,161,0,0,-8,167,-50,0,0,-85,73,0,-74,0,-9,0,0,-82,436,89,0,0,-87,76,0,0,0,-71,112,0,-94,118,-99,0,-86,0,0,-102,54,0,-93,0,486,0,208,58,0,0,613,0,-81,0,-41,354,0,0,310,1815,-94,0,0,-77,461,0,-65,0,0,-94,250,0,-66,479,0,0,336,-76,0,0,3,0,-72,0,40,343,-97,0,0,0,-97,16,0,-74,0,132,698,0,-36,230,0,0,0,-79,332,0,-78,193,0,0,-5,205,-96,0,-82,0,0,-12,0,54,0,0,524,-71,158,-99,0,0,-86,126,0,0,-12,0,0,-71,732,120,-96,0,0,0,0,-88,0,683,143,-52,-93,0,-60,134,0,0,-92,0,-84,305,0,0,-99,48,0,131,-87,0,0,-91,0,-83,236,0,0,-19,0,-90,126,-96,0,-92,0,0,0,-91,67,0,0,-56,539,94,-98,0,-90,0,0,-72,0,-94,0,323,0,-89,99,-98,0,0,-86,0,0,854,-71,0,-74,1394,0,69,1423,0,0,-80,0,0,-75,734,0,-55,282,0,492,-94,0,0,-76,0,344,-88,0,0,-100,265,0,-52,344,0,0,0,-97,0,0,352,-86,0,0,-28,192,274,0,0,-97,0,-99,0,-92,306,0,3,0,215,-88,0,-71,0,0,0,-75,191,0,0,-14,215,-95,-97,0,-79,0,0,-97,0,-9,0,15,0,392,150,-98,0,-77,0,0,-95,0,-8,0,0,22,166,-96,-97,0,-75,0,0,0,-31,137,0,345,0,-83,119,-97,0,-73,0,0,0,-54,0,115,-38,0,155,-94,-96,0,0,0,-92,128,-76,0,0,0,341,-71,-10,142,0,0,-98,15,0,-97,0,0,-42,804,0,-91,90,0,0,-69,0,-79,0,60,1124,0,0,146,1415,-99,0,0,306,-80,0,0,0,-8,365,0,109,517,-99,0,0,-80,0,453,-90,0,0,44,0,-17,326,-99,0,0,-76,0,-80,330,0,0,-88,0,-42,244,-98,0,0,-76,0,280,-88,0,0,-87,0,-49,199,-97,0,0,154,0,-79,108,0,0,0,-106,174,169,-96,0,0,-93,0,-86,489,0,0,7,0,494,132,-100,0,0,-74,0,170,-94,0,0,-11,0,521,164,-50,0,0,-91,0,-83,327,0,0,-13,0,348,95,-98,0,0,-89,0,-89,278,0,0,0,-62,124,114,-99,0,0,-87,0,-30,327,0,0,-31,0,104,-110,-98,0,-88,0,0,-95,0,-99,101,0,0,578,-53,77];
const NMODELS=6;
const TREESPER=12;
const PLATT_A=1.4867401969665959;
const PLATT_B=0.7279811169316073;
const TEMP=1.8;
const POST_MU=[[0.9405020462055456, -0.008082504927365628], [1.0095796317996797, 0.0009992343466836296], [1.2198271143795882, 0.026521082380330244], [0.8545818956468665, -0.023163447007112037]];
const POST_SD=[0.017, 0.004];
const POST_PRIOR=[0.35294117647058826, 0.17647058823529413, 0.35294117647058826, 0.11764705882352941];

function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0; }
function med(xs) {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[n >> 1] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}
function slope(ys) {
  const n = ys.length;
  if (n < 2) return 0;
  const mx = (n - 1) / 2, my = mean(ys);
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - mx) * (ys[i] - my); den += (i - mx) * (i - mx); }
  return den ? num / den : 0;
}
function pct(sortedVals, v) {
  let lo = 0, hi = sortedVals.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sortedVals[m] <= v) lo = m + 1; else hi = m; }
  return sortedVals.length ? lo / sortedVals.length : 0.5;
}
function kindPosterior(dr, ds) {
  const out = [];
  let tot = 0;
  for (let k = 0; k < 4; k++) {
    const dw = (dr - POST_MU[k][0]) / POST_SD[0];
    const dsl = (ds - POST_MU[k][1]) / POST_SD[1];
    const v = POST_PRIOR[k] * Math.exp(-0.5 * (dw * dw + dsl * dsl));
    out.push(v); tot += v;
  }
  return tot > 0 ? out.map((v) => v / tot) : [0.25, 0.25, 0.25, 0.25];
}
function daily14(g) {
  let d = Array.isArray(g.daily_visits) ? g.daily_visits.map((x) => Number(x) || 0) : [];
  if (d.length < 14) d = new Array(14 - d.length).fill(0).concat(d);
  else d = d.slice(-14);
  return d;
}
function snapshotContext(games) {
  const wr = [], sl = [];
  for (const g of games) {
    if ((Number(g.visits) || 0) >= 25000) {
      const d = Array.isArray(g.daily_visits) ? g.daily_visits.map((x) => Number(x) || 0) : [];
      if (d.length >= 14) {
        const dd = d.slice(-14);
        wr.push(dd.slice(7).reduce((a, b) => a + b, 0) / Math.max(dd.slice(0, 7).reduce((a, b) => a + b, 0), 1));
        sl.push(slope(dd.map((x) => Math.log1p(x))));
      }
    }
  }
  const driftWr = wr.length ? med(wr) : 1.0;
  const driftSl = sl.length ? med(sl) : 0.0;
  const elig = games.filter((g) => (Number(g.visits) || 0) < 25000);
  const l3s = elig.map((g) => {
    const d = daily14(g);
    return Math.log1p(mean(d.slice(-3)));
  }).sort((a, b) => a - b);
  const sls = elig.map((g) => slope(daily14(g).map((x) => Math.log1p(x)))).sort((a, b) => a - b);
  const tot = games.reduce((a, g) => a + (Number(g.visits) || 0), 0) || 1;
  return { driftWr, driftSl, l3s, sls, medL3: med(l3s), medSl: med(sls), tot, post: kindPosterior(driftWr, driftSl) };
}
function gameFeatures(g, ctx) {
  const visits = Number(g.visits) || 0;
  const favs = Number(g.favorites) || 0;
  const sess = Number(g.avg_session_min) || 0;
  const age = Number(g.days_since_release) || 1;
  const d = daily14(g);
  const actN = Math.min(14, Math.max(1, Math.floor(age)));
  const act = d.slice(14 - actN);
  const lg = d.map((x) => Math.log1p(x));
  const lga = act.map((x) => Math.log1p(x));
  const favShare = favs / Math.max(visits, 1);
  const young = age < 14 ? 1 : 0;
  const vYoung = age <= 4 ? 1 : 0;
  const last3 = mean(d.slice(-3)), last7 = mean(d.slice(-7)), prev7 = mean(d.slice(0, 7));
  const first3a = mean(act.slice(0, 3));
  const mx = Math.max(...d), md = med(act);
  const below = act.filter((x) => x < mx);
  const despiked = below.length ? mean(below) : md;
  const sAll = slope(lga), s7 = slope(lg.slice(-7)), s4 = slope(lg.slice(-4));
  const sFirst = slope(lga.slice(0, Math.max(2, Math.floor(lga.length / 2))));
  const span = Math.max(1, act.length - 1);
  const sRob = (Math.log1p(last3) - Math.log1p(first3a)) / span;
  const sMin = Math.min(sAll, s7, sRob);
  const sSqrt = slope(act.map((x) => Math.sqrt(x)));
  const need = Math.max(1, 100000 - visits);
  const r = Math.min(Math.max(Math.exp(Math.min(Math.max(sRob, -0.3), 0.35)), 0.7), 1.42);
  let projGeo = 0;
  for (let i = 1; i <= 30; i++) projGeo += Math.pow(r, i);
  projGeo *= last3;
  let argmaxI = 0;
  for (let i = 1; i < 14; i++) if (d[i] > d[argmaxI]) argmaxI = i;
  const mAct = mean(act);
  const sd = Math.sqrt(mean(act.map((x) => (x - mAct) * (x - mAct))));
  const cv = sd / Math.max(mAct, 1);
  let incN = 0;
  for (let i = 1; i < act.length; i++) if (act[i] > act[i - 1]) incN++;
  const inc = incN / Math.max(1, act.length - 1);
  const logl3 = Math.log1p(last3);
  const sumD = d.reduce((a, b) => a + b, 0);
  const f = [
    Math.log1p(visits), Math.log1p(favs), favShare, sess, Math.log1p(sess),
    Math.log(age), young, vYoung, Math.log1p(sumD), Math.log1p(mAct),
    Math.log1p(d[13]), logl3, Math.log1p(last7), Math.log1p(prev7), Math.log1p(mx),
    Math.log1p(md), Math.log1p(despiked), sAll, s7, s4,
    sFirst, sRob, sMin,
    Math.log((d.slice(7).reduce((a, b) => a + b, 0) + 1) / (d.slice(0, 7).reduce((a, b) => a + b, 0) + 1)),
    Math.log((d.slice(-3).reduce((a, b) => a + b, 0) + 1) / (d.slice(-6, -3).reduce((a, b) => a + b, 0) + 1)),
    Math.log((d[13] + 1) / (mean(d.slice(-4, -1)) + 1)),
    Math.log((mx + 1) / (md + 1)), (13 - argmaxI) / 13,
    Math.log((last3 + 1) / (mx + 1)), cv,
    act.filter((x) => x === 0).length / act.length,
    d[13] / Math.max(sumD, 1), s7 - sFirst,
    Math.log(Math.min(need / Math.max(last3, 1), 400)),
    Math.log(need / Math.max(sumD, 1)),
    Math.log((last3 * 30) / need),
    Math.log(Math.max(projGeo, 1) / need),
    Math.log(Math.max(visits, 1) / ctx.tot),
    logl3 - ctx.medL3, sAll - ctx.medSl,
    ctx.driftWr, ctx.driftSl, sAll * (ctx.driftWr - 1),
    sAll * favShare, sAll * Math.log1p(sess), sAll * young,
    sMin * favShare, sMin * Math.log1p(sess), logl3 * sAll,
    young * sess, young * sRob, Math.log(age) * sAll,
    favShare * sess, pct(ctx.l3s, logl3), pct(ctx.sls, sAll),
    Math.log(Math.max(visits + last3 * 30, 1) / 100000),
    Math.log1p(d.filter((x) => x >= 1000).length),
    Math.log1p(d[12] + d[13]), Math.log1p(d.slice(-5).reduce((a, b) => a + b, 0)),
    Math.log((d.slice(-5).reduce((a, b) => a + b, 0) + 1) / (d.slice(-10, -5).reduce((a, b) => a + b, 0) + 1)),
    Math.max(...d.slice(-3)) / Math.max(mx, 1), inc,
    Math.log1p(visits / Math.max(age, 1)), sSqrt, Math.log1p(first3a),
  ];
  const despikedSeries = act.map((x) => (x === mx ? md : x));
  const sDesp = slope(despikedSeries.map((x) => Math.log1p(x)));
  const sustain = Math.min(sFirst, s7);
  const sLast3 = (lg[13] - lg[11]) / 2;
  const dropPeak = Math.log1p(mx) - Math.log1p(d[13]);
  const postPeak = argmaxI < 13 ? mean(d.slice(argmaxI + 1)) : d[13];
  const top3 = mean([...d].sort((a, b) => b - a).slice(0, 3));
  const rMin = Math.min(Math.max(Math.exp(Math.min(Math.max(sMin, -0.3), 0.3)), 0.74), 1.35);
  let projMin = 0, projDecay = 0;
  for (let i = 1; i <= 30; i++) { projMin += Math.pow(rMin, i); projDecay += Math.pow(rMin, i) * Math.pow(0.99, i); }
  projMin *= last3; projDecay *= last3;
  const second = [...d].sort((a, b) => b - a)[1];
  const post = ctx.post;
  f.push(
    sDesp, sustain, sLast3, dropPeak, Math.log1p(postPeak),
    Math.log((last3 + 1) / (top3 + 1)),
    act.filter((x) => x >= 0.5 * mx).length / act.length,
    Math.log(Math.max(projDecay, 1) / need),
    Math.log(Math.max(projMin, 1) / need),
    Math.log((second + 1) / (mx + 1)),
    post[0], post[2], sAll * post[2], sMin * post[0],
    Math.log(Math.min(need / Math.max(despiked, 1), 400)),
    Math.log((d[13] + 1) / (despiked + 1)),
    sustain * favShare, sDesp * Math.log1p(sess),
  );
  const actn = act.length;
  const damp = actn / (actn + 6);
  const rDamp = Math.min(Math.max(Math.exp(Math.min(Math.max(sRob * damp, -0.3), 0.35)), 0.7), 1.42);
  let projDamp = 0;
  for (let i = 1; i <= 30; i++) projDamp += Math.pow(rDamp, i);
  projDamp *= last3;
  const rDampMin = Math.min(Math.max(Math.exp(Math.min(Math.max(sMin * damp, -0.3), 0.3)), 0.74), 1.35);
  let projDampMin = 0;
  for (let i = 1; i <= 30; i++) projDampMin += Math.pow(rDampMin, i);
  projDampMin *= last3;
  f.push(
    Math.log(Math.max(projDamp, 1) / need),
    Math.log(Math.max(projDampMin, 1) / need),
    sRob * Math.log(actn), sMin * Math.log(actn),
    Math.log1p(visits) * sMin,
    age >= 14 ? sRob : 0,
    visits / 25000, Math.log(actn),
    sMin * visits / 25000,
    vYoung * (Math.log1p(top3) - Math.log1p(last3)),
    projDampMin / need * sess / 20,
    Math.log(Math.max(projDampMin, 1) / need) * favShare * 10,
  );
  return f.map((x) => (Number.isFinite(x) ? x : 0));
}
function subtreeSize(i) {
  if (TF[i] < 0) return 1;
  const l = subtreeSize(i + 1);
  return 1 + l + subtreeSize(i + 1 + l);
}
const TREE_SIZES = [];
for (let t = 0; t + 1 < STARTS.length; t++) {
  const sizes = [];
  for (let i = STARTS[t]; i < STARTS[t + 1]; i++) sizes.push(TF[i] >= 0 ? subtreeSize(i + 1) : 1);
  TREE_SIZES.push(sizes);
}
function predictRaw(f) {
  let total = 0;
  for (let m = 0; m < NMODELS; m++) {
    let s = BASES[m];
    for (let t = 0; t < TREESPER; t++) {
      const ti = m * TREESPER + t;
      const start = STARTS[ti];
      let i = start;
      while (TF[i] >= 0) {
        i = f[TF[i]] * 1000 <= TT[i] ? i + 1 : i + 1 + TREE_SIZES[ti][i - start];
      }
      s += TV[i] / 1000;
    }
    total += s;
  }
  return total / NMODELS;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const W = [];
for (let i = 1; i <= 10; i++) W.push(1 / Math.log2(i + 1));
const WPREF = [0];
for (let i = 0; i < 10; i++) WPREF.push(WPREF[i] + W[i]);
const COUNTS = [[2, 4], [4, 8], [11, 18], [0, 0]];
function chooseCount(probs, post, ns) {
  const n = probs.length;
  if (n === 0) return 0;
  const kmax = Math.min(10, n);
  const ev = new Array(kmax + 1).fill(0);
  const rng = mulberry32(20261205);
  const cum = [post[0], post[0] + post[1], post[0] + post[1] + post[2], 1];
  const keys = new Float64Array(n);
  const arr = new Float64Array(n);
  const invP = new Float64Array(n);
  for (let i = 0; i < n; i++) invP[i] = 1 / Math.max(probs[i], 1e-6);
  for (let s = 0; s < ns; s++) {
    const u = rng();
    let kind = 0;
    while (kind < 3 && u > cum[kind]) kind++;
    const lo = COUNTS[kind][0], hi = COUNTS[kind][1];
    const C = lo + Math.floor(rng() * (hi - lo + 1));
    if (C === 0) { ev[0] += 5; continue; }
    for (let i = 0; i < n; i++) {
      keys[i] = -Math.log(1 - rng()) * invP[i];
    }
    const cEff = Math.min(C, n);
    arr.set(keys);
    let loI = 0, hiI = n - 1;
    const target = cEff - 1;
    while (loI < hiI) {
      const piv = arr[(loI + hiI) >> 1];
      let i = loI, j = hiI;
      while (i <= j) {
        while (arr[i] < piv) i++;
        while (arr[j] > piv) j--;
        if (i <= j) { const t = arr[i]; arr[i] = arr[j]; arr[j] = t; i++; j--; }
      }
      if (target <= j) hiI = j;
      else if (target >= i) loI = i;
      else break;
    }
    const thresh = arr[target];
    const denomBase = Math.min(C, 10);
    let gain = 0;
    for (let k = 1; k <= kmax; k++) {
      if (keys[k - 1] <= thresh) gain += W[k - 1];
      const sc = gain / WPREF[Math.max(k, denomBase)];
      ev[k] += 2 * ((sc >= 0.2 ? 1 : 0) + (sc >= 0.4 ? 1 : 0) + (sc >= 0.6 ? 1 : 0));
    }
  }
  for (let k = 0; k <= kmax; k++) ev[k] /= ns;
  let best = -1, bestK = 0;
  for (let k = kmax; k >= 0; k--) {
    if (ev[k] > best) { best = ev[k]; bestK = k; }
  }
  if (post[0] >= 0.7) {
    // quiet weeks have 2-4 breakouts: k=2 weakly dominates k=1; prefer small k
    for (let k = 2; k <= kmax; k++) {
      if (ev[k] >= best - 0.4) return k;
    }
    return Math.max(bestK, 2);
  }
  // elsewhere prefer the largest k within a hair of the best EV (count upside)
  for (let k = kmax; k >= 0; k--) {
    if (ev[k] >= best - 0.1) return k;
  }
  return bestK;
}
function pickDir(cands, fallback) {
  for (const c of cands) if (c && isAbsolute(c)) return c;
  return fallback;
}
function run() {
  const inDir = pickDir([process.env.MAKEFUN_INPUT_DIR, process.env.INPUT_DIR], "/input");
  const outDir = pickDir([process.env.MAKEFUN_OUTPUT_DIR, process.env.OUTPUT_DIR], "/output");
  const files = readdirSync(inDir).filter((x) => x.endsWith(".in"));
  if (!files.length) return;
  const id = files[0].slice(0, -3);
  const snap = JSON.parse(readFileSync(join(inDir, files[0]), "utf8"));
  const games = Array.isArray(snap.games) ? snap.games : [];
  const ctx = snapshotContext(games);
  const rows = [];
  const seenIds = new Set();
  for (const g of games) {
    if (!g || typeof g.id !== "string") continue;
    if ((Number(g.visits) || 0) >= 25000) continue;
    if (seenIds.has(g.id)) continue;
    seenIds.add(g.id);
    const f = gameFeatures(g, ctx);
    rows.push({ id: g.id, raw: predictRaw(f), z84: f[84] });
  }
  // blend: age-damped projection (feature 84), standardized within snapshot
  const m84 = mean(rows.map((r) => r.z84));
  const sd84 = Math.sqrt(mean(rows.map((r) => (r.z84 - m84) * (r.z84 - m84)))) || 1;
  const scored = rows.map((r) => {
    const logit = (PLATT_A * (r.raw + 0.3 * ((r.z84 - m84) / sd84)) + PLATT_B) * TEMP;
    return { id: r.id, p: 1 / (1 + Math.exp(-logit)) };
  });
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const k = chooseCount(scored.map((x) => x.p), ctx.post, 8000);
  const ranked = [...new Set(scored.slice(0, k).map((x) => x.id))];
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, id + ".out"), JSON.stringify({ ranked }));
}
try {
  run();
} catch {
  try {
    const inDir = pickDir([process.env.MAKEFUN_INPUT_DIR, process.env.INPUT_DIR], "/input");
    const outDir = pickDir([process.env.MAKEFUN_OUTPUT_DIR, process.env.OUTPUT_DIR], "/output");
    const files = readdirSync(inDir).filter((x) => x.endsWith(".in"));
    if (files.length) {
      mkdirSync(outDir, { recursive: true });
      writeFileSync(join(outDir, files[0].slice(0, -3) + ".out"), JSON.stringify({ ranked: [] }));
    }
  } catch {}
}
