/* Solar AI analysis engine. Pure functions, no DOM: runs in the browser and in Node (for tests).
   Pipeline per window: 48 features -> XGBoost probabilities -> PV physics check -> weather check ->
   Isolation Forest anomaly score -> adaptive confidence decision -> severity -> energy/cost. */
(function (root) {
'use strict';
const SIG = ['vdc1','vdc2','idc1','idc2','irr','pvt','pdc1','pdc2','pdc_total','vdc_diff','idc_diff','pdc_diff'];
const REQ = SIG.slice(0, 6);
const NAMES = ['Normal','ShortCircuit','Degradation','OpenCircuit','Shadowing','Unknown anomaly'];
const UNKNOWN = 5;
// Which physics signatures are consistent with each ML class
const COMPAT = {0:['healthy'], 1:['short','mismatch'], 2:['mismatch','deficit'], 3:['open','mismatch'], 4:['mismatch','deficit']};
const CLASS_RISK = {0:0.30, 1:1.00, 2:0.40, 3:0.60, 4:0.30, 5:0.50};
const STATUS = {
  normal:    {label:'Normal operation',         fault:false, review:false},
  confirmed: {label:'Confirmed fault',          fault:true,  review:false},
  probable:  {label:'Probable fault',           fault:true,  review:false},
  review:    {label:'Needs manual verification',fault:true,  review:true},
  anomaly:   {label:'Unknown anomaly',          fault:true,  review:true},
  weather:   {label:'Weather-related, not a fault', fault:false, review:false},
  lowlight:  {label:'Low light, not assessed',  fault:false, review:false},
};
const DEFAULTS = {tariff:8, currency:'₹', dt:1, yieldKwh:1500, tauHigh:0.90, tauLow:0.60, kwp:0};

/* ---------- CSV ---------- */
const num = s => s == null || String(s).trim() === '' ? NaN : +s;
function parseCSV(txt) {
  const L = txt.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
  const sep = (L[0].match(/;/g) || []).length > (L[0].match(/,/g) || []).length ? ';' : ',';
  const h = L[0].split(sep).map(s => s.trim().replace(/^"|"$/g, '').toLowerCase());
  const ix = REQ.map(c => h.indexOf(c)), ms = REQ.filter((c, i) => ix[i] < 0);
  if (ms.length) throw new Error('Missing columns: ' + ms.join(', ') + '. Found: ' + h.join(', '));
  const li = h.indexOf('label');
  const ti = ['timestamp','datetime','date_time','time','date'].map(c => h.indexOf(c)).find(i => i >= 0);
  const rows = [], lab = [], ts = [];
  let skipped = 0;
  for (let i = 1; i < L.length; i++) {
    if (!L[i].trim()) continue;
    const p = L[i].split(sep), v = ix.map(j => num(p[j]));
    if (!v.every(Number.isFinite)) { skipped++; continue; }
    rows.push(v);
    if (li >= 0) lab.push(num(p[li]));
    if (ti != null && ti >= 0) { const raw = (p[ti] || '').replace(/^"|"$/g, ''); const n = +raw; ts.push(Number.isFinite(n) ? n * 1000 : Date.parse(raw)); }
  }
  const tsOk = ts.length === rows.length && ts.length > 1 && ts.every(Number.isFinite);
  return {rows, lab: li >= 0 ? lab : null, ts: tsOk ? ts : null, skipped};
}

/* ---------- XGBoost ---------- */
function prepModel(MODEL) { MODEL.T.forEach(t => { if (!(t.c instanceof Float32Array)) t.c = Float32Array.from(t.c); }); return MODEL; }
function proba(MODEL, x) {
  const m = Float64Array.from(MODEL.b || new Array(MODEL.n).fill(0));
  for (let i = 0; i < MODEL.T.length; i++) {
    const t = MODEL.T[i]; let k = 0;
    while (t.l[k] >= 0) { const v = x[t.f[k]]; k = v !== v ? (t.d[k] ? t.l[k] : t.r[k]) : (v < t.c[k] ? t.l[k] : t.r[k]); }
    m[MODEL.t[i]] += t.c[k];
  }
  const mx = Math.max(...m); let s = 0;
  const p = Array.from(m, v => { v = Math.exp(v - mx); s += v; return v; });
  return p.map(v => v / s);
}

/* ---------- Isolation Forest (sklearn export) ---------- */
function cPath(n) { if (n <= 1) return 0; if (n === 2) return 1; return 2 * (Math.log(n - 1) + 0.5772156649015329) - 2 * (n - 1) / n; }
function anomalyScore(AN, f) {
  let depth = 0;
  for (const t of AN.trees) {
    let k = 0, d = 0;
    while (t.l[k] >= 0) { k = Math.fround(f[t.f[k]]) <= t.t[k] ? t.l[k] : t.r[k]; d++; }
    depth += d + cPath(t.n[k]);
  }
  return Math.pow(2, -(depth / AN.trees.length) / cPath(AN.psi));
}

/* ---------- Signals and features ---------- */
function signals(rows) {
  const n = rows.length, S = SIG.map(() => new Float64Array(n));
  rows.forEach((r, i) => { const [a, b, c, d, e, f] = r; S[0][i]=a; S[1][i]=b; S[2][i]=c; S[3][i]=d; S[4][i]=e; S[5][i]=f;
    S[6][i]=a*c; S[7][i]=b*d; S[8][i]=a*c+b*d; S[9][i]=a-b; S[10][i]=c-d; S[11][i]=a*c-b*d; });
  return S;
}
function windowEnds(n, W, ST) { const out = []; for (let e = Math.ceil((W - 1) / ST) * ST; e < n; e += ST) out.push(e); return out; }
function featureVector(S, e, W, FI, nF) {
  const x = new Float32Array(nF);
  SIG.forEach((s, k) => { const a = S[k]; let sum = 0, mn = Infinity, mx = -Infinity;
    for (let i = e - W + 1; i <= e; i++) { const v = a[i]; sum += v; if (v < mn) mn = v; if (v > mx) mx = v; }
    const mean = sum / W; let q = 0; for (let i = e - W + 1; i <= e; i++) { const d = a[i] - mean; q += d * d; }
    x[FI[s + '_mean']] = mean; x[FI[s + '_std']] = Math.sqrt(q / (W - 1)); x[FI[s + '_min']] = mn; x[FI[s + '_max']] = mx; });
  return x;
}
const mean = (a, i0, i1) => { let s = 0; for (let i = i0; i <= i1; i++) s += a[i]; return s / (i1 - i0 + 1); };
const sd = (a, i0, i1) => { const m = mean(a, i0, i1); let q = 0; for (let i = i0; i <= i1; i++) q += (a[i] - m) ** 2; return Math.sqrt(q / (i1 - i0)); };

/* ---------- PV physics ---------- */
function expectedPower(PH, g, t) { return PH.p_stc * (g / 1000) * (1 + PH.gamma * (t - 25)); }
function physicsWindow(PH, S, pexp, e, W) {
  const a = e - W + 1, G = mean(S[4], a, e), T = mean(S[5], a, e), PE = mean(pexp, a, e);
  const V1 = mean(S[0], a, e), V2 = mean(S[1], a, e), I1 = mean(S[2], a, e), I2 = mean(S[3], a, e);
  const P1 = mean(S[6], a, e), P2 = mean(S[7], a, e), P = P1 + P2;
  const cvG = sd(S[4], a, e) / Math.max(G, 1e-6);
  const o = {G, T, Pexp: PE, P, P1, P2, V1, V2, I1, I2, cvG, assessed: G >= PH.g_min && PE > 1e-6};
  if (!o.assessed) { o.verdict = 'lowlight'; o.text = 'Irradiance ' + G.toFixed(0) + ' W/m² is too low to judge.'; return o; }
  const vt = 1 + PH.beta * (T - 25), cl = v => Math.min(3, Math.max(0, v));
  const cv = (k) => sd(S[k], a, e) / Math.max(Math.abs(mean(S[k], a, e)), 1e-6);
  o.pr = P / PE; o.pr1 = P1 / (PE / 2); o.pr2 = P2 / (PE / 2);
  o.vr1 = V1 / (PH.v_ref[0] * vt); o.vr2 = V2 / (PH.v_ref[1] * vt);
  o.ir1 = I1 / (PH.i_ref[0] * G / 1000); o.ir2 = I2 / (PH.i_ref[1] * G / 1000);
  o.anom = [o.pr, o.pr1, o.pr2, o.vr1, o.vr2, o.ir1, o.ir2, cv(6), cv(7), cvG].map(cl);
  const pct = v => (v * 100).toFixed(0) + '%';
  const iLo = Math.min(o.ir1, o.ir2), iHi = Math.max(o.ir1, o.ir2), wk = o.ir1 < o.ir2 ? 1 : 2;
  const vrel = Math.min(V1, V2) / Math.max(V1, V2, 1e-6), vk = V1 < V2 ? 1 : 2;
  const prel = Math.min(P1, P2) / Math.max(P1, P2, 1e-6), pk = P1 < P2 ? 1 : 2;
  if (iHi < 0.15) { o.verdict = 'deficit'; o.string = 0;
    o.text = 'Both strings deliver almost no current (' + pct(o.pr) + ' of expected power): inverter off, curtailment or a sensor fault.'; }
  else if (iLo < 0.15 || iLo / iHi < 0.15) { o.verdict = 'open'; o.string = wk;
    o.text = 'String ' + wk + ' current has collapsed to ' + pct(wk === 1 ? o.ir1 : o.ir2) + ' of expected while string ' + (3 - wk) + ' works.'; }
  else if (vrel < 0.88) { o.verdict = 'short'; o.string = vk;
    o.text = 'String ' + vk + ' voltage is ' + pct(1 - vrel) + ' below string ' + (3 - vk) + ' with current still flowing.'; }
  else if (prel < 0.85) { o.verdict = 'mismatch'; o.string = pk;
    o.text = 'String ' + pk + ' delivers ' + pct(1 - prel) + ' less power than string ' + (3 - pk) + ' under the same sunlight.'; }
  else if (o.pr < PH.pr_healthy) { o.verdict = 'deficit'; o.string = 0;
    o.text = 'Both strings deliver ' + pct(o.pr) + ' of the power expected for ' + G.toFixed(0) + ' W/m² and ' + T.toFixed(0) + ' °C.'; }
  else { o.verdict = 'healthy'; o.string = 0;
    o.text = 'Output is ' + pct(o.pr) + ' of the physics expectation and both strings are balanced.'; }
  return o;
}

/* ---------- Decision: physics + weather + anomaly + adaptive confidence ---------- */
function decide(w, PH, opt) {
  const ph = w.ph, pred = w.pred, conf = w.conf, notes = [];
  let tau = opt.tauHigh;
  if (ph.assessed && ph.cvG > 0.10) { tau += 0.05; notes.push('Unstable sunlight: confidence needed raised to ' + Math.round(Math.min(.99, tau) * 100) + '%.'); }
  if (ph.assessed && ph.G < 200) { tau += 0.05; notes.push('Weak sunlight: confidence needed raised.'); }
  tau = Math.min(0.99, tau); w.tau = tau;
  w.agree = ph.assessed ? COMPAT[pred].includes(ph.verdict) : null;
  if (!ph.assessed) { w.status = 'lowlight'; w.cls = null; return; }
  if (pred === 0) {
    const physAlarm = ph.verdict === 'open' || ph.verdict === 'short' || (ph.verdict === 'deficit' && ph.pr < PH.pr_alarm);
    if (physAlarm) { w.status = 'review'; w.cls = 0; notes.push('Physics disagrees with the ML "Normal" result: ' + ph.text); }
    else if (w.anomaly) { w.status = 'anomaly'; w.cls = UNKNOWN; notes.push('Operating pattern unlike anything in the training data.'); }
    else { w.status = 'normal'; w.cls = 0; }
  } else {
    if ((pred === 2 || pred === 4) && ph.verdict === 'healthy' && ph.cvG > 0.05) {
      w.status = 'weather'; w.cls = 0; notes.push('Power follows the measured sunlight: the drop is explained by clouds, not a fault.');
    } else if (w.anomaly && !w.agree) { w.status = 'anomaly'; w.cls = UNKNOWN; notes.push('Unusual pattern that physics does not match to ' + NAMES[pred] + '.'); }
    else if (conf >= tau && w.agree && w.margin >= 0.2) w.status = 'confirmed';
    else if (conf >= opt.tauLow && w.agree) w.status = 'probable';
    else { w.status = 'review';
      notes.push(!w.agree ? 'Physics check does not support ' + NAMES[pred] + ': ' + ph.text : 'Confidence ' + Math.round(conf * 100) + '% is below the ' + Math.round(opt.tauLow * 100) + '% needed.'); }
    if (w.cls == null) w.cls = pred;
  }
  w.notes = notes;
}

/* ---------- Recommendations ---------- */
const REC = {
  0: {title:'Check inverter and sensors', steps:['Compare inverter log with the measured power for this period.','Check for curtailment, MPPT faults or inverter trips.','Verify irradiance and temperature sensors are clean and calibrated.']},
  1: {title:'Isolate the string and test insulation', steps:['Open the DC isolator of the affected string before touching it: a DC short is an arc and fire risk.','Run thermal imaging for hot spots and burnt connectors.','Measure insulation resistance (Riso) and check bypass diodes and junction boxes.','Replace damaged modules, cables or MC4 connectors.']},
  2: {title:'Measure the I-V curve of the string', steps:['Clean the modules and re-check if output recovers (soiling).','Trace the I-V curve and compare with the datasheet.','Use electroluminescence or thermal imaging to find cracked cells and PID.','Compare the yearly loss with the warranty limit (about 0.5–0.8 % per year).']},
  3: {title:'Restore string continuity', steps:['Check the string fuse and DC isolator of the affected string.','Inspect MC4 connectors and cables for disconnection or rodent damage.','Measure open-circuit voltage module by module to find the break.']},
  4: {title:'Remove the source of shade', steps:['Inspect for new obstructions: trees, buildings, poles, bird droppings, dust lines.','Trim vegetation and clean the affected rows.','If the shade is permanent, consider module-level optimizers or re-stringing.']},
  5: {title:'Inspect manually: unknown pattern', steps:['Treat as unverified: the pattern does not match any known fault class.','Check sensors and data logging first (stuck values, wrong scaling).','Inspect the array on site and record what you find to retrain the model.']},
};
const PRIO = {High:{p:'P1', when:'within 24 hours'}, Medium:{p:'P2', when:'within 7 days'}, Low:{p:'P3', when:'at the next scheduled visit'}};
function recommend(ev) {
  const r = REC[ev.cls] || REC[5], s = ev.string ? 'string ' + ev.string : 'the array';
  const pre = ev.review ? 'Verify on site before dispatching repairs. ' : '';
  return {title: r.title, target: s, steps: r.steps, priority: PRIO[ev.severity].p, when: PRIO[ev.severity].when,
    summary: pre + PRIO[ev.severity].p + ' (' + ev.severity + ' severity, ' + Math.round(ev.conf * 100) + '% confidence): ' + r.title.toLowerCase() + ' on ' + s + ', ' + PRIO[ev.severity].when + '.'};
}

/* ---------- Statistics helpers ---------- */
function median(a) { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }
function theilSen(xs, ys) {   // robust slope; subsamples pairs for long series
  const n = xs.length; if (n < 3) return {slope: 0, intercept: ys[0] || 0};
  const sl = [], step = Math.max(1, Math.floor(n / 150));
  for (let i = 0; i < n; i += step) for (let j = i + 1; j < n; j += step) if (xs[j] !== xs[i]) sl.push((ys[j] - ys[i]) / (xs[j] - xs[i]));
  const slope = median(sl); return {slope, intercept: median(xs.map((x, i) => ys[i] - slope * x))};
}

/* ---------- Main analysis ---------- */
function analyze(parsed, ctx, optIn) {
  const opt = Object.assign({}, DEFAULTS, optIn || {});
  const {META, MODEL, PHYS: PH, ANOM} = ctx, FI = ctx.FI || Object.fromEntries(META.feature_columns.map((n, i) => [n, i]));
  const {rows, lab, ts} = parsed, n = rows.length, W = META.window || 64, ST = META.step || 32;
  if (n < W + 1) throw new Error('Need at least ' + (W + 1) + ' valid rows; found ' + n + '.');
  const S = signals(rows), pexp = new Float64Array(n);
  for (let i = 0; i < n; i++) pexp[i] = expectedPower(PH, S[4][i], S[5][i]);
  // seconds represented by each row
  const dts = new Float64Array(n).fill(opt.dt);
  if (ts) { const d = []; for (let i = 1; i < n; i++) d.push((ts[i] - ts[i - 1]) / 1000); const md = median(d.filter(v => v > 0)) || opt.dt;
    for (let i = 0; i < n; i++) { const v = i ? (ts[i] - ts[i - 1]) / 1000 : md; dts[i] = v > 0 && v <= 5 * md ? v : md; } }
  const ends = windowEnds(n, W, ST), out = [], t0 = (typeof performance !== 'undefined' ? performance : Date).now();
  let mlMs = 0;
  ends.forEach((e, i) => {
    const m0 = (typeof performance !== 'undefined' ? performance : Date).now();
    const x = featureVector(S, e, W, FI, META.feature_columns.length), p = proba(MODEL, x);
    mlMs += (typeof performance !== 'undefined' ? performance : Date).now() - m0;
    let pred = 0; p.forEach((v, k) => { if (v > p[pred]) pred = k; });
    const sorted = [...p].sort((a, b) => b - a);
    let act = null;
    if (lab) { const c = {}; for (let j = e - W + 1; j <= e; j++) c[lab[j]] = (c[lab[j]] || 0) + 1; act = +Object.keys(c).sort((a, b) => c[b] - c[a] || a - b)[0]; }
    const ph = physicsWindow(PH, S, pexp, e, W);
    const w = {i, e, x, p, pred, conf: p[pred], margin: sorted[0] - sorted[1], act, ph, anomaly: false, ascore: null, notes: []};
    if (ANOM && ph.assessed) { w.ascore = anomalyScore(ANOM, ph.anom); w.anomaly = w.ascore > ANOM.thr; }
    decide(w, PH, opt);
    // rows "owned" by this window (non-overlapping) for energy accounting
    const own0 = i === 0 ? 0 : ends[i - 1] + 1, own1 = i === ends.length - 1 ? n - 1 : e;
    let ee = 0, ea = 0, sec = 0;
    for (let j = own0; j <= own1; j++) { sec += dts[j]; if (ph.assessed) { ee += pexp[j] * dts[j]; ea += S[8][j] * dts[j]; } }
    w.own = [own0, own1]; w.sec = sec; w.eExpKwh = ee / 3.6e6; w.eActKwh = ea / 3.6e6; w.lossKwh = Math.max(0, w.eExpKwh - w.eActKwh);
    out.push(w);
  });
  const ms = ((typeof performance !== 'undefined' ? performance : Date).now() - t0) / out.length;

  /* events: consecutive windows with the same fault class and a fault status */
  const events = []; let cur = null;
  out.forEach(w => {
    const isF = STATUS[w.status].fault;
    const key = isF ? w.cls + (STATUS[w.status].review ? 'r' : '') : null;
    if (isF && cur && cur.key === key && cur.last === w.i - 1) { cur.w.push(w); cur.last = w.i; }
    else { if (cur) events.push(cur); cur = isF ? {key, cls: w.cls, review: STATUS[w.status].review, w: [w], last: w.i} : null; }
  });
  if (cur) events.push(cur);
  const kwp = opt.kwp > 0 ? opt.kwp : PH.p_stc / 1000;
  events.forEach((ev, k) => {
    const ws = ev.w, sum = (f) => ws.reduce((s, w) => s + f(w), 0);
    ev.id = k + 1; ev.start = ws[0].e - W + 1; ev.end = ws[ws.length - 1].e; ev.windows = ws.length;
    ev.sec = sum(w => w.sec); ev.conf = sum(w => w.conf) / ws.length;
    ev.lossKwh = sum(w => w.lossKwh); ev.expKwh = sum(w => w.eExpKwh);
    const pe = sum(w => w.ph.Pexp), pa = sum(w => w.ph.P);
    ev.lossFrac = pe > 0 ? Math.max(0, 1 - pa / pe) : 0;
    const strs = ws.map(w => w.ph.string).filter(s => s); ev.string = strs.length ? +Object.entries(strs.reduce((c, s) => (c[s] = (c[s] || 0) + 1, c), {})).sort((a, b) => b[1] - a[1])[0][0] : 0;
    const statuses = ws.map(w => w.status); ev.status = statuses.includes('confirmed') ? 'confirmed' : statuses[0];
    const lossN = Math.min(1, ev.lossFrac / 0.25), durN = Math.min(1, ws.length / 8);
    ev.score = 0.40 * lossN + 0.25 * CLASS_RISK[ev.cls] + 0.20 * durN + 0.15 * ev.conf;
    ev.severity = ev.score >= 0.60 || (ev.cls === 1 && ev.status === 'confirmed') ? 'High' : ev.score >= 0.35 ? 'Medium' : 'Low';
    ev.costLoss = ev.lossKwh * opt.tariff;
    ev.name = ev.cls === 0 ? 'Unexplained power loss' : NAMES[ev.cls];
    ev.rec = recommend(ev);
    ev.physText = ws[ws.length >> 1].ph.text;
    ws.forEach(w => { w.event = ev.id; w.severity = ev.severity; });
    delete ev.w; delete ev.last; ev.first = ws[0].i; ev.lastWin = ws[ws.length - 1].i;
  });

  /* energy and cost */
  const tot = {exp: 0, act: 0, lost: 0, byStatus: {}, byClass: {}};
  out.forEach(w => { if (!w.ph.assessed) return; tot.exp += w.eExpKwh; tot.act += w.eActKwh; tot.lost += w.lossKwh;
    tot.byStatus[w.status] = (tot.byStatus[w.status] || 0) + w.lossKwh;
    if (STATUS[w.status].fault) tot.byClass[w.cls] = (tot.byClass[w.cls] || 0) + w.lossKwh; });
  const faultLost = ['confirmed','probable'].reduce((s, k) => s + (tot.byStatus[k] || 0), 0);
  const reviewLost = ['review','anomaly'].reduce((s, k) => s + (tot.byStatus[k] || 0), 0);
  const seconds = out.reduce((s, w) => s + w.sec, 0);
  const energy = {expKwh: tot.exp, actKwh: tot.act, lostKwh: tot.lost, faultKwh: faultLost, reviewKwh: reviewLost,
    otherKwh: Math.max(0, tot.lost - faultLost - reviewLost), byClass: tot.byClass, byStatus: tot.byStatus,
    cost: tot.lost * opt.tariff, faultCost: faultLost * opt.tariff, reviewCost: reviewLost * opt.tariff,
    lossShare: tot.exp > 0 ? (faultLost + reviewLost) / tot.exp : 0, kwp, seconds, currency: opt.currency, tariff: opt.tariff};
  energy.annualKwh = kwp * opt.yieldKwh * energy.lossShare; energy.annualCost = energy.annualKwh * opt.tariff;

  const R = {out, events, energy, ms, mlMs: mlMs / out.length, n, W, ST, opt, hasTs: !!ts, ts: ts ? [ts[0], ts[n - 1]] : null};
  R.trends = trends(R, PH);
  R.warnings = warnings(R, PH, ctx.history || []);
  return R;
}

/* ---------- Trends and predictive maintenance ---------- */
function trends(R, PH) {
  const ok = R.out.filter(w => w.ph.assessed && w.ph.G >= 200 && (w.status === 'normal' || w.status === 'weather'));
  const xs = ok.map(w => w.i), f = k => ok.map(w => w.ph[k]);
  const fit = ys => { const t = theilSen(xs, ys); return {slope100: t.slope * 100, intercept: t.intercept}; };
  const third = Math.max(1, Math.floor(ok.length / 3));
  const delta = k => ok.length >= 6 ? median(ok.slice(-third).map(w => w.ph[k])) - median(ok.slice(0, third).map(w => w.ph[k])) : 0;
  const T = {n: ok.length, xs, pr: f('pr'), pr1: f('pr1'), pr2: f('pr2'),
    fitPr: fit(f('pr')), fitPr1: fit(f('pr1')), fitPr2: fit(f('pr2')),
    dPr: delta('pr'), dPr1: delta('pr1'), dPr2: delta('pr2'), dVr1: delta('vr1'), dVr2: delta('vr2'),
    prMedian: median(f('pr')), imbalance: median(ok.map(w => w.ph.pr1 - w.ph.pr2))};
  // periods: by day if timestamps cover >= 2 days, otherwise 4 equal parts
  const nP = 4, per = [];
  for (let k = 0; k < nP; k++) {
    const ws = R.out.slice(Math.floor(k * R.out.length / nP), Math.floor((k + 1) * R.out.length / nP)); if (!ws.length) continue;
    const as = ws.filter(w => w.ph.assessed), cnt = {};
    ws.forEach(w => { if (STATUS[w.status].fault) cnt[w.cls] = (cnt[w.cls] || 0) + 1; });
    const top = Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a])[0];
    per.push({k: k + 1, from: ws[0].e - R.W + 1, to: ws[ws.length - 1].e, windows: ws.length, assessed: as.length,
      faultPct: as.length ? ws.filter(w => STATUS[w.status].fault).length / as.length : 0,
      prMedian: median(as.filter(w => w.status === 'normal' || w.status === 'weather').map(w => w.ph.pr)),
      lostKwh: ws.reduce((s, w) => s + w.lossKwh, 0), top: top == null ? null : +top, counts: cnt});
  }
  T.periods = per;
  const fc = {}; R.events.forEach(e => { fc[e.cls] = (fc[e.cls] || 0) + 1; });
  T.frequent = Object.entries(fc).map(([c, k]) => ({cls: +c, events: k})).sort((a, b) => b.events - a.events);
  // projection: windows until PR (healthy windows) falls to 85 %
  const s = T.fitPr.slope100 / 100, last = T.n ? T.fitPr.intercept + s * xs[xs.length - 1] : NaN;
  T.prNow = last; T.toThreshold = s < 0 && last > 0.85 ? (0.85 - last) / s : null;
  return T;
}
function warnings(R, PH, history) {
  const T = R.trends, W = [], pc = v => (v * 100).toFixed(1) + '%';
  const unit = R.hasTs ? 'over this period' : 'across this file';
  if (T.n >= 6 && T.dPr <= -0.03) W.push({level: T.dPr <= -0.08 ? 'critical' : 'warning', title: 'Performance is declining',
    text: 'Performance ratio of healthy windows fell ' + pc(-T.dPr) + ' ' + unit + '.' + (T.toThreshold ? ' At this rate it reaches 85% in about ' + (R.ts ? Math.round(T.toThreshold * (R.ts[1] - R.ts[0]) / 864e5 / R.out.length) + ' days.' : Math.round(T.toThreshold) + ' more windows.') : ''),
    action: 'Schedule an I-V curve test and cleaning before the next maintenance cycle.'});
  [['1', T.dPr1, T.dVr1], ['2', T.dPr2, T.dVr2]].forEach(([k, dp, dv]) => {
    if (T.n >= 6 && dp <= -0.04) W.push({level: 'warning', title: 'String ' + k + ' output drifting down', text: 'String ' + k + ' performance fell ' + pc(-dp) + ' ' + unit + ' while sunlight was normal.', action: 'Inspect string ' + k + ' for soiling, cracked cells or PID.'});
    if (T.n >= 6 && dv <= -0.03) W.push({level: 'warning', title: 'String ' + k + ' voltage drifting down', text: 'String ' + k + ' voltage fell ' + pc(-dv) + ' after temperature correction: an early sign of cell or bypass-diode faults.', action: 'Check modules of string ' + k + ' with thermal imaging.'});
  });
  if (T.n >= 6 && Math.abs(T.imbalance) >= 0.08) { const k = T.imbalance > 0 ? 2 : 1;
    W.push({level: 'warning', title: 'String ' + k + ' under-performs', text: 'In healthy windows string ' + k + ' delivers ' + pc(Math.abs(T.imbalance)) + ' less than the other string.', action: 'Compare string ' + k + ' I-V curve with string ' + (3 - k) + '.'}); }
  T.frequent.filter(f => f.events >= 3).forEach(f => W.push({level: 'warning', title: f.cls === UNKNOWN ? 'Recurring unknown patterns' : f.cls === 0 ? 'Recurring unexplained power loss' : 'Recurring ' + NAMES[f.cls] + ' faults',
    text: f.events + ' separate ' + (f.cls === 0 ? 'unexplained power-loss' : NAMES[f.cls]) + ' events in this file. Repeated events usually have a single root cause.', action: (REC[f.cls] || REC[5]).title + '.'}));
  const P = T.periods; if (P.length >= 2) { const deg = p => (p.counts[2] || 0) / Math.max(1, p.assessed);
    if (deg(P[P.length - 1]) - deg(P[0]) >= 0.10) W.push({level: 'warning', title: 'Degradation is becoming more frequent', text: 'Degradation windows rose from ' + pc(deg(P[0])) + ' in the first period to ' + pc(deg(P[P.length - 1])) + ' in the last.', action: 'Plan an electroluminescence or I-V inspection.'}); }
  const as = R.out.filter(w => w.ph.assessed), dis = as.filter(w => w.agree === false && w.status !== 'weather').length;
  if (as.length && dis / as.length > 0.10) W.push({level: 'info', title: 'Physics and ML disagree often', text: pc(dis / as.length) + ' of assessed windows do not match the physics expectation.', action: 'Check irradiance/temperature sensor calibration and the array rating in Settings.'});
  const hot = as.filter(w => w.ph.T > 65).length; if (as.length && hot / as.length > 0.10) W.push({level: 'info', title: 'High module temperature', text: pc(hot / as.length) + ' of windows run above 65 °C, which costs about ' + (Math.abs(PH.gamma) * 40 * 100).toFixed(0) + '% of power.', action: 'Check ventilation behind the modules.'});
  const h = history.filter(x => Number.isFinite(x.prMedian)).slice(-6);
  if (h.length >= 3) { const d = h[h.length - 1].prMedian - h[0].prMedian;
    if (d <= -0.03) W.push({level: 'warning', title: 'Decline across saved analyses', text: 'Median performance ratio fell ' + pc(-d) + ' over your last ' + h.length + ' analyses.', action: 'Treat as long-term degradation: book an inspection.'}); }
  const crit = R.events.filter(e => e.severity === 'High');
  if (crit.length) W.unshift({level: 'critical', title: crit.length + ' high-severity fault' + (crit.length > 1 ? 's' : '') + ' need action', text: crit.map(e => e.name + ' on ' + (e.string ? 'string ' + e.string : 'the array')).filter((v, i, a) => a.indexOf(v) === i).join('; ') + '.', action: 'Dispatch maintenance within 24 hours.'});
  if (!W.length) W.push({level: 'ok', title: 'No early warnings', text: 'No gradual decline or recurring fault pattern found in this file.', action: 'Continue routine monitoring.'});
  return W;
}

/* ---------- Explainable AI: exact Shapley values over the 12 signals ---------- */
function explain(ctx, x, cls, baseline) {
  const {META, MODEL} = ctx, cols = META.feature_columns, G = SIG.length;
  const groups = SIG.map(s => cols.map((c, i) => c.startsWith(s + '_') && SIG.indexOf(c.slice(0, c.lastIndexOf('_'))) === SIG.indexOf(s) ? i : -1).filter(i => i >= 0));
  const v = new Float64Array(1 << G), z = new Float32Array(cols.length);
  for (let m = 0; m < (1 << G); m++) {
    for (let g = 0; g < G; g++) { const src = (m >> g) & 1 ? x : baseline; for (const i of groups[g]) z[i] = src[i]; }
    v[m] = proba(MODEL, z)[cls];
  }
  const fact = [1]; for (let i = 1; i <= G; i++) fact[i] = fact[i - 1] * i;
  const wgt = s => fact[s] * fact[G - s - 1] / fact[G];
  const pc = m => { let c = 0; while (m) { c += m & 1; m >>= 1; } return c; };
  const phi = new Float64Array(G);
  for (let g = 0; g < G; g++) { const bit = 1 << g; let s = 0;
    for (let m = 0; m < (1 << G); m++) if (!(m & bit)) s += wgt(pc(m)) * (v[m | bit] - v[m]); phi[g] = s; }
  // single-feature occlusion for the most influential individual inputs
  const base = proba(MODEL, x)[cls], feat = [];
  cols.forEach((c, i) => { const z2 = Float32Array.from(x); z2[i] = baseline[i]; feat.push({feature: c, delta: base - proba(MODEL, z2)[cls], value: x[i], normal: baseline[i]}); });
  feat.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
  const sig = SIG.map((s, g) => ({signal: s, phi: phi[g], value: x[cols.indexOf(s + '_mean')], normal: baseline[cols.indexOf(s + '_mean')]}));
  return {cls, fx: v[(1 << G) - 1], fb: v[0], signals: sig.sort((a, b) => Math.abs(b.phi) - Math.abs(a.phi)), features: feat.slice(0, 8)};
}
const SIGNAME = {vdc1:'String 1 voltage', vdc2:'String 2 voltage', idc1:'String 1 current', idc2:'String 2 current', irr:'Irradiance', pvt:'Module temperature',
  pdc1:'String 1 power', pdc2:'String 2 power', pdc_total:'Total power', vdc_diff:'Voltage difference', idc_diff:'Current difference', pdc_diff:'Power difference'};
const UNIT = {vdc1:'V', vdc2:'V', idc1:'A', idc2:'A', irr:'W/m²', pvt:'°C', pdc1:'W', pdc2:'W', pdc_total:'W', vdc_diff:'V', idc_diff:'A', pdc_diff:'W'};
function explainText(ex, names) {
  const top = ex.signals.filter(s => s.phi > 0.01).slice(0, 3);
  if (!top.length) return 'No single signal stands out: the prediction is close to the normal-operation baseline.';
  const f = v => Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
  return 'Classified as ' + names(ex.cls) + ' mainly because ' + top.map(s => SIGNAME[s.signal].toLowerCase() + ' averaged ' + f(s.value) + ' ' + UNIT[s.signal] + ' (normal ' + f(s.normal) + ' ' + UNIT[s.signal] + ', +' + Math.round(s.phi * 100) + ' pts)').join('; ') + '.';
}

const API = {SIG, REQ, NAMES, UNKNOWN, STATUS, DEFAULTS, REC, SIGNAME, UNIT, parseCSV, prepModel, proba, anomalyScore, signals, windowEnds,
  featureVector, expectedPower, physicsWindow, analyze, explain, explainText, recommend, median, theilSen};
if (typeof module !== 'undefined' && module.exports) module.exports = API; else root.SolarEngine = API;
})(typeof window !== 'undefined' ? window : globalThis);
