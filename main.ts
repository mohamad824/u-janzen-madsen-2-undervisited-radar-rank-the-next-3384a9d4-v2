// Undervisited Radar: a gradient-boosted tree ensemble ranks eligible
// games by breakout probability; seeded Monte Carlo picks the list length.
import * as fs from "node:fs";
import * as path from "node:path";

// ---------- model parameters (replaced by trained values) ----------
const DRIFT_MU = [0.9486, 1.0337, 1.2428, 0.8683]; // quiet, normal, viral, empty
const KIND_PRIOR = [6 / 17, 3 / 17, 6 / 17, 2 / 17];
// Each model: [baseLogit, trees]; each tree is a preorder node list
// [feature, threshold] for splits, [-1, leafValue] for leaves.
const DRIFT_SIGMA = 0.024260457787050754;
const PLATT_A = 1.477858492854114;
const PLATT_B = 0.76763278641522;
const TEMP = 0.8;
const MODELS: any[] = [
[-2.8349,[[[65,1.37],[73,0.998],[65,0.487],[-1,-0.074],[40,0.872],[-1,-0.036],[21,1.12],[-1,0.717],[-1,-0.065],[-1,0.546],[79,0.148],[-1,0.139],[-1,1.164]],[[65,0.487],[73,0.992],[-1,-0.073],[40,0.903],[-1,-0.018],[-1,0.562],[40,0.385],[-1,0.015],[37,102.0],[-1,-0.01],[59,0.961],[-1,0.475],[-1,-0.07]],[[65,0.487],[73,0.998],[40,2.13],[-1,-0.079],[-1,0.044],[-1,0.28],[2,4.56],[-1,0.008],[27,1.03],[21,0.251],[-1,-0.006],[-1,0.328],[-1,-0.083]],[[65,0.487],[73,0.992],[-1,-0.07],[46,1.02],[-1,-0.031],[-1,0.343],[29,-2.57],[-1,-0.089],[27,1.03],[40,0.385],[-1,0.059],[-1,0.25],[-1,-0.081]],[[65,0.487],[73,0.992],[57,0.969],[-1,-0.075],[18,0.119],[-1,-0.08],[-1,0.452],[-1,0.147],[55,0.661],[-1,-0.088],[24,-0.301],[-1,-0.081],[-1,0.181]],[[66,-0.114],[58,0.702],[-1,-0.086],[-1,-0.006],[40,0.385],[-1,-0.026],[27,1.03],[52,0.194],[21,0.828],[-1,-0.097],[-1,0.138],[-1,0.221],[-1,-0.082]],[[65,0.903],[41,2.67],[-1,-0.078],[22,0.0],[-1,-0.09],[46,1.0],[-1,-0.057],[3,17.8],[-1,0.021],[30,-0.0898],[-1,0.555],[-1,0.16],[-1,0.123]],[[66,-0.114],[58,0.702],[-1,-0.084],[73,0.776],[-1,-0.071],[73,0.789],[-1,0.454],[-1,0.025],[40,0.385],[-1,-0.028],[27,1.03],[-1,0.13],[-1,-0.081]],[[65,0.903],[41,2.59],[-1,-0.077],[73,0.714],[-1,-0.089],[46,1.0],[-1,-0.061],[24,-0.293],[-1,0.407],[-1,0.103],[21,0.251],[-1,-0.093],[-1,0.115]],[[66,-0.114],[58,0.702],[-1,-0.082],[46,1.12],[-1,-0.063],[9,4.56],[-1,-0.084],[-1,0.183],[41,2.16],[-1,-0.023],[55,0.964],[-1,0.114],[-1,-0.074]],[[65,1.37],[41,2.5],[-1,-0.074],[73,0.714],[-1,-0.089],[73,0.789],[-1,0.182],[-1,0.027],[21,0.251],[-1,-0.092],[2,4.56],[-1,-0.017],[-1,0.137]],[[41,1.6],[-1,-0.087],[73,0.653],[-1,-0.09],[78,-2.91],[1,0.0814],[-1,0.727],[-1,-0.047],[55,0.594],[-1,-0.089],[46,0.892],[-1,-0.096],[-1,0.084]]]],
[-2.86437,[[[78,0.637],[65,0.479],[73,0.998],[-1,-0.073],[-1,0.559],[58,0.628],[-1,-0.031],[73,0.775],[-1,-0.07],[-1,0.799],[57,0.295],[-1,0.101],[-1,1.2]],[[65,0.479],[73,0.994],[-1,-0.073],[1,0.0375],[-1,-0.072],[-1,0.523],[79,0.158],[-1,0.063],[29,-2.56],[-1,-0.08],[38,0.0569],[-1,0.513],[-1,0.105]],[[65,0.479],[73,0.998],[-1,-0.069],[-1,0.286],[29,-2.56],[-1,-0.087],[27,1.03],[27,0.127],[-1,-0.021],[60,0.857],[-1,0.091],[-1,0.332],[-1,-0.082]],[[65,0.479],[73,0.994],[-1,-0.07],[46,1.0],[-1,-0.075],[-1,0.308],[55,0.66],[-1,-0.086],[27,1.03],[40,0.385],[-1,0.058],[-1,0.246],[-1,-0.081]],[[65,0.322],[22,5.21],[-1,-0.073],[40,0.995],[-1,-0.066],[21,-0.275],[-1,0.402],[-1,-0.064],[79,0.158],[58,0.804],[-1,-0.061],[-1,0.172],[-1,0.181]],[[65,0.322],[22,5.21],[-1,-0.071],[40,0.995],[-1,-0.064],[-1,0.225],[29,-2.56],[-1,-0.086],[60,0.857],[-1,0.008],[27,0.127],[-1,-0.083],[-1,0.18]],[[65,0.322],[22,5.21],[-1,-0.069],[40,0.995],[-1,-0.062],[-1,0.181],[41,2.15],[-1,0.003],[25,0.339],[40,1.62],[-1,0.203],[-1,0.03],[-1,0.023]],[[65,0.322],[40,2.14],[22,6.46],[-1,-0.076],[-1,0.095],[46,1.12],[-1,-0.086],[10,5.08],[-1,-0.067],[-1,0.497],[55,0.66],[-1,-0.086],[-1,0.106]],[[65,0.322],[40,0.995],[-1,-0.083],[46,1.12],[-1,-0.066],[42,4.54],[-1,-0.084],[73,0.713],[-1,-0.077],[24,-0.195],[-1,0.74],[-1,0.145],[-1,0.08]],[[66,-0.114],[58,0.698],[-1,-0.078],[46,1.12],[-1,-0.063],[11,0.0275],[-1,-0.083],[-1,0.186],[65,1.4],[18,0.137],[-1,0.113],[-1,-0.06],[-1,0.12]],[[65,0.322],[40,0.995],[-1,-0.081],[73,0.714],[-1,-0.08],[60,0.523],[30,-0.277],[-1,-0.075],[24,-0.243],[-1,0.464],[-1,0.124],[-1,-0.088],[-1,0.066]],[[41,1.6],[-1,-0.087],[44,0.349],[46,1.02],[-1,-0.021],[78,-2.83],[-1,0.466],[41,2.51],[53,0.87],[-1,-0.096],[-1,0.122],[-1,0.124],[-1,-0.085]]]],
[-2.92242,[[[65,1.37],[78,-0.202],[-1,-0.067],[40,0.914],[-1,-0.06],[15,0.172],[-1,0.838],[-1,0.007],[79,0.147],[3,19.4],[-1,-0.081],[-1,0.613],[-1,1.245]],[[65,0.487],[21,-5.27],[-1,0.284],[-1,-0.072],[40,0.38],[-1,0.019],[27,1.02],[55,0.66],[-1,-0.073],[21,0.251],[-1,0.007],[-1,0.543],[-1,-0.079]],[[65,0.487],[21,-5.27],[46,0.985],[-1,-0.075],[-1,0.388],[-1,-0.07],[37,101.0],[-1,-0.042],[40,0.38],[-1,0.057],[50,0.523],[-1,0.33],[-1,-0.073]],[[65,0.487],[22,6.53],[-1,-0.068],[1,0.047],[-1,-0.074],[-1,0.338],[29,-2.56],[-1,-0.085],[27,1.02],[21,0.252],[-1,-0.026],[-1,0.248],[-1,-0.082]],[[65,0.487],[41,3.73],[-1,-0.072],[80,0.495],[-1,-0.085],[53,0.497],[23,-0.0919],[-1,-0.059],[-1,0.52],[-1,-0.081],[2,4.56],[-1,-0.001],[-1,0.183]],[[65,0.487],[41,3.73],[-1,-0.07],[80,0.495],[-1,-0.084],[53,0.497],[27,0.15],[-1,0.137],[-1,0.55],[-1,-0.079],[41,2.14],[-1,0.016],[-1,0.163]],[[66,-0.114],[58,0.699],[-1,-0.083],[46,1.12],[-1,-0.068],[-1,0.118],[23,1.22],[29,-1.67],[40,0.939],[-1,-0.07],[-1,0.118],[-1,0.168],[-1,-0.089]],[[65,0.322],[41,3.73],[-1,-0.069],[22,-0.00205],[-1,-0.084],[53,0.497],[-1,0.225],[-1,-0.078],[79,0.147],[58,0.804],[-1,-0.076],[-1,0.121],[-1,0.132]],[[65,0.776],[41,2.6],[-1,-0.077],[73,0.713],[-1,-0.09],[46,1.01],[-1,-0.035],[78,-1.56],[-1,0.603],[-1,0.129],[29,-2.56],[-1,-0.085],[-1,0.112]],[[66,-0.114],[58,0.699],[-1,-0.081],[73,0.776],[-1,-0.068],[80,0.588],[52,0.0321],[-1,-0.066],[55,0.64],[-1,0.599],[-1,0.076],[-1,-0.029],[-1,0.075]],[[65,0.776],[41,2.5],[-1,-0.076],[73,0.713],[-1,-0.089],[57,0.614],[-1,-0.052],[60,0.527],[27,0.157],[-1,0.063],[-1,0.383],[-1,0.004],[-1,0.081]],[[41,1.6],[-1,-0.087],[73,0.653],[-1,-0.091],[78,-2.91],[1,0.0814],[-1,0.738],[-1,-0.047],[46,1.01],[45,0.929],[-1,-0.058],[-1,0.128],[-1,0.092]]]],
[-3.11532,[[[66,0.000604],[65,0.492],[73,0.994],[-1,-0.074],[-1,0.358],[58,0.626],[-1,-0.056],[14,0.255],[-1,0.879],[-1,-0.065],[60,0.863],[-1,-0.067],[-1,1.44]],[[65,0.492],[73,0.998],[-1,-0.07],[-1,0.369],[79,0.146],[58,0.856],[-1,-0.042],[-1,0.259],[41,1.59],[-1,-0.08],[60,0.855],[-1,0.084],[-1,0.503]],[[65,0.492],[22,6.53],[-1,-0.07],[1,0.0469],[-1,-0.074],[-1,0.519],[2,4.56],[-1,-0.016],[44,0.226],[57,0.294],[-1,0.025],[-1,0.337],[-1,-0.079]],[[65,0.357],[41,3.83],[-1,-0.075],[66,-0.117],[-1,-0.035],[28,-0.828],[-1,0.62],[-1,-0.063],[25,0.339],[41,1.63],[-1,-0.084],[-1,0.249],[-1,-0.001]],[[65,0.492],[41,3.83],[-1,-0.072],[80,0.5],[-1,-0.082],[53,0.497],[-1,0.338],[-1,-0.069],[10,5.63],[-1,-0.085],[1,0.0294],[-1,-0.034],[-1,0.197]],[[65,0.357],[73,0.95],[-1,-0.069],[58,0.788],[-1,-0.053],[-1,0.362],[25,0.396],[41,1.63],[-1,-0.083],[1,0.021],[-1,-0.078],[-1,0.184],[-1,-0.044]],[[65,0.931],[37,271.0],[-1,-0.075],[45,-0.0085],[-1,-0.087],[35,0.266],[24,-0.242],[-1,0.662],[-1,-0.042],[-1,0.051],[25,0.339],[-1,0.156],[-1,-0.009]],[[65,0.357],[41,3.98],[-1,-0.068],[22,-0.0134],[-1,-0.078],[24,-0.293],[-1,0.37],[-1,0.071],[2,5.68],[-1,0.042],[27,0.956],[-1,0.188],[-1,-0.075]],[[30,-0.108],[43,0.995],[-1,-0.075],[-1,0.118],[41,2.5],[79,0.564],[-1,-0.077],[-1,0.077],[46,0.892],[-1,-0.085],[59,0.968],[-1,0.143],[-1,-0.076]],[[65,0.931],[41,2.5],[-1,-0.078],[73,0.713],[-1,-0.088],[46,1.0],[-1,-0.011],[58,0.839],[-1,0.055],[-1,0.351],[2,4.56],[-1,-0.04],[-1,0.115]],[[37,92.0],[-1,-0.082],[46,1.02],[19,0.0422],[-1,-0.075],[-1,0.052],[29,-2.77],[2,2.89],[-1,-0.042],[-1,0.789],[30,-0.108],[-1,-0.083],[-1,0.107]],[[41,1.6],[-1,-0.091],[44,0.324],[43,0.695],[68,-0.124],[-1,0.539],[-1,-0.041],[46,1.02],[75,-2.09],[-1,-0.058],[-1,0.099],[-1,0.098],[-1,-0.082]]]],
[-3.1239,[[[66,-0.00405],[65,0.487],[-1,-0.064],[58,0.626],[-1,-0.053],[27,0.698],[21,0.384],[-1,0.052],[-1,1.135],[-1,-0.061],[60,0.866],[-1,0.075],[-1,1.387]],[[65,0.487],[41,3.72],[-1,-0.076],[0,7.17],[-1,0.629],[-1,0.01],[79,0.163],[42,6.13],[-1,-0.086],[-1,0.229],[2,5.09],[-1,0.03],[-1,0.514]],[[65,0.487],[41,3.72],[-1,-0.074],[22,0.0],[-1,-0.085],[53,0.497],[-1,0.499],[-1,-0.074],[41,2.14],[-1,-0.013],[25,0.339],[-1,0.341],[-1,0.073]],[[65,0.309],[41,3.72],[-1,-0.074],[66,-0.112],[-1,-0.022],[28,-0.869],[-1,0.576],[-1,-0.061],[79,0.163],[58,0.803],[-1,-0.051],[-1,0.196],[-1,0.237]],[[66,-0.116],[19,0.317],[-1,-0.069],[-1,0.134],[40,0.378],[-1,-0.029],[27,0.994],[50,0.523],[62,5.51],[-1,0.047],[-1,0.243],[-1,-0.071],[-1,-0.08]],[[65,0.309],[41,3.72],[-1,-0.071],[80,0.495],[-1,-0.085],[10,6.73],[53,0.481],[-1,0.394],[-1,-0.056],[-1,-0.033],[10,6.11],[-1,-0.028],[-1,0.158]],[[66,-0.116],[19,0.317],[-1,-0.065],[-1,0.1],[38,0.00655],[75,-2.35],[43,0.998],[-1,-0.024],[50,5e-08],[-1,0.214],[-1,-0.071],[-1,0.224],[-1,0.018]],[[65,0.487],[41,3.72],[-1,-0.067],[80,0.495],[-1,-0.084],[55,0.925],[-1,0.204],[-1,-0.073],[2,5.43],[-1,0.027],[73,0.674],[-1,-0.078],[-1,0.175]],[[65,0.309],[46,1.12],[-1,-0.074],[42,4.57],[-1,-0.087],[78,-2.91],[-1,0.655],[3,23.5],[-1,-0.023],[-1,0.318],[2,5.43],[-1,0.021],[-1,0.133]],[[9,6.0],[46,1.12],[-1,-0.083],[-1,-0.004],[73,0.68],[-1,-0.089],[46,0.892],[-1,-0.085],[79,-1.58],[-1,0.333],[30,-0.0976],[-1,-0.078],[-1,0.112]],[[9,6.0],[1,0.0769],[-1,-0.079],[-1,0.011],[73,0.68],[-1,-0.088],[27,0.16],[-1,-0.016],[38,0.00655],[-1,0.151],[2,5.82],[-1,-0.101],[-1,0.083]],[[73,0.68],[-1,-0.087],[61,6.67],[-1,-0.089],[56,0.329],[46,1.12],[-1,-0.054],[-1,0.535],[52,0.0937],[-1,-0.065],[35,0.263],[-1,0.241],[-1,0.062]]]],
[-2.88387,[[[64,0.635],[65,0.492],[73,0.998],[-1,-0.072],[-1,0.53],[58,0.628],[-1,-0.069],[73,0.765],[-1,-0.072],[-1,0.91],[41,1.59],[-1,0.109],[-1,1.172]],[[65,0.492],[73,0.993],[-1,-0.072],[46,1.0],[-1,-0.072],[-1,0.51],[79,0.157],[58,0.804],[-1,-0.054],[-1,0.272],[30,-0.00266],[-1,-0.073],[-1,0.443]],[[65,0.492],[73,0.993],[-1,-0.071],[40,0.899],[-1,-0.03],[-1,0.411],[10,5.63],[-1,-0.086],[27,1.04],[40,0.384],[-1,0.061],[-1,0.325],[-1,-0.084]],[[65,0.492],[41,3.73],[-1,-0.074],[80,0.495],[-1,-0.086],[53,0.498],[23,-0.0907],[-1,-0.06],[-1,0.532],[-1,-0.074],[79,0.157],[-1,0.036],[-1,0.22]],[[65,0.492],[41,3.73],[-1,-0.073],[80,0.495],[-1,-0.085],[53,0.498],[-1,0.288],[-1,-0.073],[29,-2.57],[-1,-0.087],[44,0.257],[-1,0.185],[-1,-0.086]],[[65,0.751],[41,3.68],[-1,-0.069],[22,-0.00301],[-1,-0.086],[-1,0.158],[40,0.384],[-1,-0.009],[21,0.251],[-1,-0.089],[37,99.0],[-1,-0.023],[-1,0.205]],[[66,-0.114],[58,0.702],[-1,-0.082],[47,1.88e-05],[-1,0.106],[-1,-0.069],[65,1.4],[18,0.137],[1,0.0342],[-1,-0.079],[-1,0.185],[-1,-0.045],[-1,0.162]],[[65,0.375],[41,3.73],[-1,-0.069],[22,-0.00301],[-1,-0.084],[-1,0.137],[29,-2.57],[-1,-0.086],[60,0.856],[-1,-0.013],[27,0.127],[-1,-0.09],[-1,0.15]],[[65,0.375],[41,2.72],[-1,-0.077],[22,0.000635],[-1,-0.089],[53,0.523],[42,5.56],[-1,0.704],[-1,0.111],[-1,-0.086],[40,0.384],[-1,-0.016],[-1,0.107]],[[66,-0.114],[41,1.59],[-1,-0.092],[73,0.664],[-1,-0.091],[78,-2.91],[-1,0.513],[-1,0.007],[40,0.384],[-1,-0.033],[27,1.04],[-1,0.111],[-1,-0.086]],[[65,0.375],[41,2.6],[-1,-0.076],[45,-0.00905],[-1,-0.089],[53,0.523],[27,0.156],[-1,0.04],[-1,0.406],[-1,-0.069],[25,0.342],[-1,0.093],[-1,-0.016]],[[37,92.0],[-1,-0.079],[43,0.646],[-1,-0.091],[50,8.45e-09],[29,-2.76],[2,2.89],[-1,-0.047],[-1,0.504],[-1,0.083],[75,-2.1],[-1,-0.056],[-1,0.102]]]],
];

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
  const ratio7Need = meanLast7 / need;
  const ratio3Need = meanLast3 / need;
  const logProjRatio = Math.log(Math.max(proj, 1) / 100000);
  const f: number[] = new Array(81).fill(0);
  f[0] = Math.log(visits + 1);
  f[1] = favShare;
  f[2] = Math.log(favorites + 1);
  f[3] = sess;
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
  f[33] = young * ratio3Need;
  f[35] = lastK(7).reduce((s, v) => s + v, 0) / Math.max(visits, 1);
  f[37] = Math.min(...lastK(7));
  f[38] = slope4 - slope7;
  f[40] = sess * favShare;
  f[41] = Math.log(favorites / age + 1);
  f[42] = Math.log(visits / age + 1);
  f[43] = last / (maxDay + 1);
  f[44] = (maxDay - last) / (maxDay + 1);
  f[45] = Math.log(meanLast3 + 1) - Math.log(mean(a.slice(0, 3)) + 1);
  f[46] = drift;
  f[47] = post[0];
  f[50] = post[3];
  f[52] = drift * ratio7Need;
  f[61] = Math.log(sumAlive + 1);
  f[62] = Math.log(meanAlive + 1);
  const projLog = (s: number): number => {
    const sc = clamp(s, -0.1, 0.3);
    let gg = 0;
    for (let k = 1; k <= 30; k++) gg += Math.exp(sc * k);
    return Math.log(Math.max(visits + meanLast3 * gg, 1) / 100000);
  };
  f[64] = projLog(slopeMin);
  f[65] = projLog(slopeTS);
  f[66] = slopeMin - reqSlope;
  f[68] = m - peakIdx >= 2 ? olsSlope(logs.slice(peakIdx)) : 0;
  f[73] = meanLast3 / (maxDay + 1);
  f[74] = slopeMin * Math.log(age);
  f[75] = Math.log((meanLast7 * Math.min(age, 30)) / 30 + 1) - Math.log(need);
  f[78] = f[64] * (Math.min(age, 14) / 14);
  f[79] = sess * favShare * slopeMin * 10;
  return f;
}

function addPercentiles(rows: { f: number[] }[], eligibleIdx: number[]): void {
  const pairs: [number, number][] = [
    [53, 13], [55, 12], [56, 28], [57, 1], [58, 3], [59, 8], [60, 16], [80, 74],
  ];
  const nE = eligibleIdx.length;
  for (const [dst, src] of pairs) {
    const sorted = eligibleIdx.map((i) => rows[i].f[src]).sort((a, b) => a - b);
    for (const i of eligibleIdx) {
      const v = rows[i].f[src];
      let lo = 0;
      let hi = nE;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (sorted[mid] < v) lo = mid + 1;
        else hi = mid;
      }
      let hi2 = lo;
      while (hi2 < nE && sorted[hi2] === v) hi2++;
      rows[i].f[dst] = nE === 0 ? 0 : (lo + 0.5 * (hi2 - lo)) / nE;
    }
  }
}

// ---------- tree ensemble inference ----------
function treeValue(nodes: any[], f: number[]): number {
  let pos = 0;
  const walk = (): number => {
    const node = nodes[pos++];
    if (node[0] < 0) return node[1];
    if (f[node[0]] <= node[1]) return walk();
    // skip the left subtree, then walk the right one
    let depth = 1;
    while (depth > 0) {
      const nd = nodes[pos++];
      depth += nd[0] < 0 ? -1 : 1;
    }
    return walk();
  };
  return walk();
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
  const NS = 6000;
  const cumPost = [post[0], post[0] + post[1], post[0] + post[1] + post[2], 1];
  const keys = new Float64Array(n);
  for (let s = 0; s < NS; s++) {
    const u = rand();
    const kind = u < cumPost[0] ? 0 : u < cumPost[1] ? 1 : u < cumPost[2] ? 2 : 3;
    if (kind === 3) {
      ev[0] += 5;
      continue;
    }
    let B = kind === 0 ? 2 + Math.floor(rand() * 3) : kind === 1 ? 4 + Math.floor(rand() * 5) : 11 + Math.floor(rand() * 8);
    if (B > n) B = n;
    for (let i = 0; i < n; i++) keys[i] = Math.pow(rand(), 1 / odds[i]);
    const sortedKeys = Float64Array.from(keys).sort();
    const thr = sortedKeys[n - B];
    const inSet = new Set<number>();
    for (let i = 0; i < n; i++) if (keys[i] > thr) inSet.add(i);
    for (let i = 0; inSet.size < B && i < n; i++) if (keys[i] === thr) inSet.add(i);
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
  if (bestK === 0 && n <= 3 && probs[0] >= 0.25) bestK = 1;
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
  let caseId = "";
  try {
    const files = fs.readdirSync(inDir).filter((x) => x.endsWith(".in")).sort();
    if (files.length === 0) return;
    caseId = files[0].slice(0, -3);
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
  } catch {
    // Any unexpected failure still yields a valid (empty) answer file.
    try {
      if (caseId) {
        fs.mkdirSync(outDir, { recursive: true });
        fs.writeFileSync(path.join(outDir, caseId + ".out"), JSON.stringify({ ranked: [] }));
      }
    } catch {
      // Nothing more can be done if even the fallback write fails.
    }
  }
}
main();
