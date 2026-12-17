/* Solar AI user interface. All analysis runs in js/engine.js inside this browser. */
(function () {
'use strict';
const E = window.SolarEngine, C = window.SolarCharts, $ = s => document.querySelector(s);
const COL = ['#00a37a', '#d63b3b', '#f2a600', '#7a4fd6', '#ee7fac', '#5f6b7a'];
const DESC = ['Both strings deliver matching power for the sunlight they receive.', 'Voltage collapses while current stays high, so output power drops sharply.',
  'Output power is lower than expected for the same sunlight and temperature.', 'Current falls toward zero while voltage stays high, as if a string were unplugged.',
  'Part of the array is shaded, so the two strings stop delivering matching power.', 'This pattern does not look like any situation the model was trained on.'];
const SKEY = 'solarai.settings', HKEY = 'solarai.history';
let META, MODEL, PHYS, ANOM, CTX, LAST = null, cur = 0, timer = null, spd = 1, FILE = 'sample.csv', XCACHE = {};
const still = matchMedia('(prefers-reduced-motion:reduce)').matches;
const nm = k => k === E.UNKNOWN ? 'Unknown anomaly' : (META && META.labels[k]) || ('Class ' + k);
const pc = (v, d = 1) => Number.isFinite(v) ? (v * 100).toFixed(d) + '%' : '–';
const say = (t, err) => { const s = $('#st'); s.textContent = t; s.className = err ? 'err' : ''; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const settings = () => Object.assign({}, E.DEFAULTS, JSON.parse(localStorage.getItem(SKEY) || '{}'));
const history = () => JSON.parse(localStorage.getItem(HKEY) || '[]');
const kwh = v => !Number.isFinite(v) ? '–' : v < 1 ? (v * 1000).toFixed(v < 0.01 ? 2 : 1) + ' Wh' : v < 100 ? v.toFixed(2) + ' kWh' : Math.round(v).toLocaleString('en-IN') + ' kWh';
const money = v => { const c = settings().currency; return !Number.isFinite(v) ? '–' : c + (v < 100 ? v.toFixed(2) : Math.round(v).toLocaleString(c === '₹' ? 'en-IN' : 'en-US')); };
const dur = s => s < 90 ? Math.round(s) + ' s' : s < 5400 ? Math.round(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h';
const colOf = w => w.status === 'lowlight' ? '#C9D2DE' : w.status === 'weather' ? '#9FC3E6' : COL[w.cls != null ? w.cls : w.pred];
const statusChip = s => '<span class="chip st-' + s + '">' + E.STATUS[s].label + '</span>';
const sevChip = (sev, p) => sev ? '<span class="chip ' + sev + '">' + sev + (p ? ' · ' + p : '') + '</span>' : '';
const winTime = i => { const R = LAST; if (!R) return ''; const w = R.out[i]; if (R.tsAll) return new Date(R.tsAll[w.e]).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'}); return 'samples ' + (w.e - R.W + 1) + '–' + w.e; };
const evTime = e => LAST.tsAll ? new Date(LAST.tsAll[e.start]).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'}) + ' – ' + new Date(LAST.tsAll[e.end]).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'}) : 'samples ' + e.start + '–' + e.end;
const U = async f => { const r = await fetch('data/' + f); if (!r.ok) throw new Error(f + ' missing'); return r; };

/* ---------- panel drawing (unchanged look) ---------- */
(function () { let c = '', f = 'M12 29'; for (let r = 0; r < 6; r++) { for (let k = 0; k < 12; k++) { const x = 12 + k * 28, y = 12 + r * 37, hot = (r == 2 || r == 3) && k >= 4 && k <= 6;
  c += '<g><rect class="cell' + (hot ? ' hot' : '') + (k >= 8 ? ' open' : '') + '" x="' + x + '" y="' + y + '" width="25" height="34" rx="3" style="--i:' + (r * 12 + k) + '"/><path class="bb" d="M' + (x + 8.5) + ' ' + (y + 2) + 'v30M' + (x + 16.5) + ' ' + (y + 2) + 'v30"/></g>'; }
  const y = 12 + r * 37 + 17; f += (r ? 'V' + y : '') + (r % 2 ? 'H12' : 'H348'); }
  $('#cells').innerHTML = c; $('#fl').setAttribute('d', 'M12 29' + f.slice(5)); })();

/* ---------- loading ---------- */
async function load() {
  try {
    const [m, mo, ph] = await Promise.all(['meta.json', 'model.json', 'physics.json'].map(f => U(f).then(r => r.json())));
    META = m; MODEL = E.prepModel(mo); PHYS = ph;
    try { ANOM = await U('anomaly.json').then(r => r.json()); } catch (e) { ANOM = null; }
    CTX = {META, MODEL, PHYS, ANOM, FI: Object.fromEntries(META.feature_columns.map((n, i) => [n, i]))};
    $('#prs').innerHTML = Object.keys(META.labels).map(k => '<div class="pr"><span>' + nm(k) + '</span><div class="t"><i id="pt' + k + '" style="background:' + COL[k] + '"></i></div><span class="num" id="pn' + k + '">0%</span></div>').join('');
    renderModel(); renderValue(null); $('#sm').disabled = false; $('#simb').disabled = false; selfTest(); sample();
  } catch (e) { console.error(e); say('Model files not found in data/. Run export_model_v2.py at the end of your Colab notebook and copy its output into the data folder.', 1); }
}
async function selfTest() {
  const b = $('#pb');
  try {
    const [csv, t] = await Promise.all([U('sample.csv').then(r => r.text()), U('selftest.json').then(r => r.json())]);
    const r = E.analyze(E.parseCSV(csv), CTX, settings()).out; let ok = 0, md = 0;
    r.forEach((w, i) => { if (t.pred[i] === w.pred) ok++; w.p.forEach((v, k) => md = Math.max(md, Math.abs(v - t.proba[i][k]))); });
    const good = ok === t.pred.length && r.length === t.pred.length; b.hidden = false; b.className = 'badge ' + (good ? 'ok' : 'bad');
    b.textContent = good ? 'Matches the notebook model on ' + ok + ' test windows' : 'Mismatch: ' + ok + '/' + t.pred.length + ' windows agree with the notebook (max gap ' + md.toExponential(1) + ')';
  } catch (e) { b.hidden = true; }
}

/* ---------- run an analysis ---------- */
let RAW = null;
function run(txt, name) {
  try {
    say('Working…'); FILE = name || 'uploaded.csv'; RAW = txt;
    const parsed = E.parseCSV(txt), opt = settings();
    const R = E.analyze(parsed, Object.assign({history: history()}, CTX), opt);
    R.file = FILE; R.tsAll = parsed.ts; R.labelled = !!parsed.lab; R.skipped = parsed.skipped; R.when = new Date();
    if (R.hasTs) R.opt.dtUsed = 'from timestamps';
    XCACHE = {}; saveHistory(R); show(R);
    say('Analysed ' + R.out.length + ' windows from ' + FILE + (parsed.skipped ? ' (' + parsed.skipped + ' rows with missing values skipped)' : '') + '. Results are below the panel.');
  } catch (e) { console.error(e); say(e.message, 1); }
}
function rerun() { if (RAW) run(RAW, FILE); }
async function sample() { try { run(await U('sample.csv').then(r => r.text()), 'sample.csv'); } catch (e) { say('Sample file missing.', 1); } }
async function simMonth() { try { run(await U('simulated_month.csv').then(r => r.text()), 'simulated_month.csv (SIMULATED)'); } catch (e) { say('Simulated demo file missing.', 1); } }

function saveHistory(R) {
  const h = history(), key = R.file + '|' + R.n, counts = {};
  R.events.forEach(e => { counts[e.cls] = (counts[e.cls] || 0) + 1; });
  const entry = {key, date: R.when.toISOString(), file: R.file, rows: R.n, windows: R.out.length,
    faultPct: R.out.filter(w => E.STATUS[w.status].fault).length / Math.max(1, R.out.filter(w => w.ph.assessed).length),
    prMedian: R.trends.prMedian, lostKwh: R.energy.lostKwh, cost: R.energy.cost, events: R.events.length,
    high: R.events.filter(e => e.severity === 'High').length, counts};
  const i = h.findIndex(x => x.key === key); if (i >= 0) h.splice(i, 1); h.push(entry);
  localStorage.setItem(HKEY, JSON.stringify(h.slice(-50)));
}

/* ---------- live inspection card ---------- */
function setWin(i, withExplain) {
  if (!LAST) return; cur = i; const w = LAST.out[i], pv = $('#pv'), h = $('#hud'), ph = w.ph;
  const sk = w.status === 'weather' ? 'weather' : w.status === 'lowlight' ? 'lowlight' : w.status === 'anomaly' ? '5' : w.status === 'review' ? 'review' : String(w.cls);
  pv.dataset.s = sk; const cc = colOf(w); h.style.setProperty('--cc', cc); pv.style.setProperty('--cc', cc); h.classList.toggle('f', E.STATUS[w.status].fault);
  const head = {normal: 'No fault detected', confirmed: 'Fault detected: ' + nm(w.cls), probable: 'Probable fault: ' + nm(w.cls), review: w.cls === 0 ? 'Check needed: power loss' : 'Check needed: ' + nm(w.cls),
    anomaly: 'Unknown anomaly', weather: 'Weather-related dip, no fault', lowlight: 'Low light, not assessed'}[w.status];
  $('#hs').textContent = head; $('#hc').textContent = 'ML ' + pc(w.conf, 0) + ' ' + nm(w.pred);
  const ev = w.event ? LAST.events[w.event - 1] : null;
  $('#hchips').innerHTML = statusChip(w.status) + (ev ? sevChip(ev.severity, ev.rec.priority) + (ev.string ? '<span class="chip">String ' + ev.string + '</span>' : '') : '') + (w.anomaly ? '<span class="chip st-anomaly">Anomaly score ' + w.ascore.toFixed(2) + '</span>' : '');
  $('#hmE').textContent = ph.assessed ? (ph.Pexp / 1000).toFixed(2) + ' kW' : '–'; $('#hmA').textContent = (ph.P / 1000).toFixed(2) + ' kW';
  $('#hmP').textContent = ph.assessed ? pc(ph.pr, 0) : '–'; $('#hmG').textContent = ph.G.toFixed(0) + ' · ' + ph.T.toFixed(0) + '°';
  $('#hd').textContent = w.status === 'weather' || w.status === 'lowlight' ? ph.text + ' ' + (w.notes[0] || '') : (w.notes[0] || (w.status === 'normal' ? DESC[0] : DESC[w.cls] || ''));
  w.p.forEach((v, k) => { const t = $('#pt' + k); if (t) { t.style.width = v * 100 + '%'; $('#pn' + k).textContent = pc(v, 0); } });
  $('#sc').value = i; $('#hw').textContent = 'Window ' + (i + 1) + ' of ' + LAST.out.length; $('#ph').style.left = ((i + .5) / LAST.out.length * 100) + '%';
  if (withExplain !== false && !timer) renderExplain(i);
}
function stop() { clearInterval(timer); timer = null; $('#pv').dataset.p = 0; $('#pp').textContent = LAST && cur >= LAST.out.length - 1 ? 'Replay' : 'Play'; if (LAST) renderExplain(cur); }
function play() { if (!LAST) return; if (cur >= LAST.out.length - 1) setWin(0, false); clearInterval(timer); $('#pv').dataset.p = 1; $('#pp').textContent = 'Pause';
  timer = setInterval(() => { if (cur >= LAST.out.length - 1) { stop(); return; } setWin(cur + 1, false); }, 550 / spd); }
$('#pp').onclick = () => timer ? stop() : play();
$('#sp').onclick = () => { spd = spd === 1 ? 2 : spd === 2 ? 4 : 1; $('#sp').textContent = spd + '×'; if (timer) play(); };
$('#sc').oninput = e => { if (timer) { clearInterval(timer); timer = null; $('#pv').dataset.p = 0; $('#pp').textContent = 'Play'; } setWin(+e.target.value); };

/* ---------- results ---------- */
function show(R) {
  LAST = R; const {out, events, energy: en} = R;
  ['#res', '#xai', '#energy', '#maint'].forEach(s => $(s).hidden = false);
  const assessed = out.filter(w => w.ph.assessed), faults = out.filter(w => E.STATUS[w.status].fault), rev = out.filter(w => E.STATUS[w.status].review);
  const high = events.filter(e => e.severity === 'High').length, lb = out.filter(w => w.act !== null);
  $('#resLead').innerHTML = esc(R.file) + ' · ' + R.n.toLocaleString() + ' samples · ' + (R.hasTs ? 'timestamps found' : 'sample interval ' + R.opt.dt + ' s (Settings)') + (/SIMULATED/.test(R.file) ? ' · <span class="chip sim">Simulated data</span>' : '');
  const cards = [[out.length, 'windows from ' + R.n.toLocaleString() + ' samples'], [events.length + (high ? ' (' + high + ' high)' : ''), 'fault events found'],
    [kwh(en.lostKwh), 'energy lost · ' + money(en.cost), 1], [pc(R.trends.prMedian), 'median performance ratio when healthy'],
    [rev.length, 'windows need manual verification'], [R.mlMs.toFixed(3) + ' ms', 'ML inference per window in this browser']];
  if (lb.length) cards.push([pc(lb.filter(w => w.act === w.pred).length / lb.length), 'ML agreement with the label column']);
  $('#cards').innerHTML = cards.map(c => '<div class="card' + (c[2] ? ' hl' : '') + '"><b>' + c[0] + '</b><span>' + c[1] + '</span></div>').join('');
  $('#warns').innerHTML = R.warnings.map(w => '<div class="warn ' + w.level + '"><i aria-hidden="true">' + ({critical: '!', warning: '!', info: 'i', ok: '✓'}[w.level]) + '</i><div><b>' + esc(w.title) + '</b><p>' + esc(w.text) + '</p><small>Action: ' + esc(w.action) + '</small></div></div>').join('');
  // distribution of final decisions
  const cat = {}; out.forEach(w => { const k = w.status === 'lowlight' ? 'Low light (not assessed)' : w.status === 'weather' ? 'Weather-related' : w.status === 'normal' ? 'Normal' : w.cls === 0 ? 'Unexplained power loss' : nm(w.cls); cat[k] = cat[k] || {n: 0, c: w.status === 'lowlight' ? '#C9D2DE' : w.status === 'weather' ? '#9FC3E6' : w.status === 'normal' ? COL[0] : w.cls === 0 ? '#8A96A8' : COL[w.cls]}; cat[k].n++; });
  $('#dist').innerHTML = Object.entries(cat).sort((a, b) => b[1].n - a[1].n).map(([k, v]) => '<div class="bar"><span><i class="sw" style="background:' + v.c + '"></i>' + k + '</span><div class="t"><i style="width:' + v.n / out.length * 100 + '%;background:' + v.c + '"></i></div><span class="num">' + v.n + ' · ' + pc(v.n / out.length) + '</span></div>').join('');
  // legend
  const used = [...new Set(out.map(w => w.status === 'lowlight' || w.status === 'weather' ? w.status : w.cls))];
  $('#tlLegend').innerHTML = used.map(k => '<span><i class="sw" style="background:' + (k === 'lowlight' ? '#C9D2DE' : k === 'weather' ? '#9FC3E6' : COL[k]) + '"></i>' + (k === 'lowlight' ? 'Low light' : k === 'weather' ? 'Weather' : nm(k)) + '</span>').join('') +
    '<span style="margin-left:12px">Bottom row:</span>' + [['confirmed', 'Confirmed'], ['probable', 'Probable'], ['review', 'Needs review (hatched)'], ['normal', 'Normal (empty)']].map(([s, l]) => '<span><i class="sw" style="background:' + (C.STATUS_FILL[s] || '#E9EEF5') + ';outline:1px solid #C9D2DE"></i>' + l + '</span>').join('');
  // events
  $('#evt').innerHTML = '<tr><th>#</th><th>Fault</th><th>When</th><th>Duration</th><th>Severity</th><th>Status</th><th>Conf.</th><th>Power loss</th><th>Energy · cost</th><th></th></tr>' + (events.length ? events.map(e => '<tr><td class="num">' + e.id + '</td><td><i class="sw" style="background:' + (e.cls === 0 ? '#8A96A8' : COL[e.cls]) + '"></i>' + esc(e.name) + (e.string ? '<br><span class="mut sm">string ' + e.string + '</span>' : '') + '</td><td class="sm">' + evTime(e) + '</td><td class="num">' + dur(e.sec) + '</td><td>' + sevChip(e.severity, e.rec.priority) + '</td><td>' + statusChip(e.status) + '</td><td class="num">' + pc(e.conf, 0) + '</td><td class="num">' + pc(e.lossFrac, 0) + '</td><td class="num">' + kwh(e.lossKwh) + '<br>' + money(e.costLoss) + '</td><td><button class="btn o s" data-go="' + e.first + '">Explain</button></td></tr>').join('') : '<tr><td colspan="10">No faults detected.</td></tr>');
  // all windows
  $('#tb').innerHTML = '<tr><th>#</th><th>When</th><th>ML prediction</th><th>Conf.</th><th>Physics</th><th>PR</th><th>Decision</th><th>Severity</th>' + (lb.length ? '<th>Label</th>' : '') + '</tr>' + out.slice(0, 600).map((w, i) => '<tr><td class="num">' + (i + 1) + '</td><td class="sm">' + winTime(i) + '</td><td><i class="sw" style="background:' + COL[w.pred] + '"></i>' + nm(w.pred) + '</td><td class="num">' + pc(w.conf, 0) + '</td><td class="sm">' + (w.ph.verdict || '') + '</td><td class="num">' + (w.ph.assessed ? pc(w.ph.pr, 0) : '–') + '</td><td>' + statusChip(w.status) + '</td><td>' + sevChip(w.severity) + '</td>' + (lb.length ? '<td>' + nm(w.act) + '</td>' : '') + '</tr>').join('');
  drawTl(); renderEnergy(R); renderMaint(R); renderValue(R);
  const sc = $('#sc'); sc.max = out.length - 1; sc.disabled = false; $('#pp').disabled = false;
  clearInterval(timer); timer = null; const first = events.length ? events[0].first : 0;
  setWin(0, false); renderExplain(first);
  if (!still) play();
}
document.addEventListener('click', e => { const b = e.target.closest('[data-go]'); if (!b || !LAST) return; const i = +b.dataset.go; if (timer) { clearInterval(timer); timer = null; $('#pv').dataset.p = 0; $('#pp').textContent = 'Play'; } setWin(i); $('#xai').scrollIntoView({behavior: still ? 'auto' : 'smooth'}); });
function drawTl() { if (!LAST) return; const c = $('#cv'), d = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight; c.width = w * d; c.height = h * d; const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); C.drawTimeline(g, w, h, LAST.out, colOf); }
const idx = ev => { const r = $('#cv').getBoundingClientRect(); return Math.max(0, Math.min(LAST.out.length - 1, Math.floor((ev.clientX - r.left) / r.width * LAST.out.length))); };
$('#cv').addEventListener('mousemove', ev => { if (!LAST) return; const i = idx(ev), w = LAST.out[i]; $('#tip').textContent = 'Window ' + (i + 1) + ' (' + winTime(i) + '): ' + E.STATUS[w.status].label + (w.cls != null && w.status !== 'normal' && w.status !== 'weather' ? ' – ' + nm(w.cls) : '') + ', ML ' + nm(w.pred) + ' ' + pc(w.conf, 0) + (w.ph.assessed ? ', PR ' + pc(w.ph.pr, 0) : ''); });
$('#cv').addEventListener('click', ev => { if (!LAST) return; stop(); setWin(idx(ev)); scrollTo({top: 0, behavior: still ? 'auto' : 'smooth'}); });
addEventListener('resize', () => { drawTl(); document.querySelectorAll('.chart').forEach(el => el._paint && el._paint()); });

/* ---------- explainable AI ---------- */
function getExplain(i) { const w = LAST.out[i], cls = w.pred; if (!XCACHE[i]) XCACHE[i] = E.explain(CTX, w.x, cls, Float32Array.from(PHYS.baseline)); return XCACHE[i]; }
function renderExplain(i) {
  if (!LAST) return; const w = LAST.out[i], ph = w.ph, ex = getExplain(i), ev = w.event ? LAST.events[w.event - 1] : null;
  $('#xTitle').textContent = 'Window ' + (i + 1) + ' · ' + winTime(i);
  $('#xChips').innerHTML = statusChip(w.status) + ' ' + (ev ? sevChip(ev.severity, ev.rec.priority) : '');
  $('#xText').textContent = E.explainText(ex, nm);
  const mx = Math.max(0.01, ...ex.signals.map(s => Math.abs(s.phi)));
  $('#xBars').innerHTML = '<div class="shap mut" style="font-size:12px"><span></span><span style="text-align:right">← lowers ' + esc(nm(ex.cls)) + '</span><span>raises →</span><span></span></div>' + ex.signals.map(s => '<div class="shap"><span>' + E.SIGNAME[s.signal] + '</span><div class="n">' + (s.phi < 0 ? '<i style="width:' + (-s.phi / mx * 100) + '%"></i>' : '') + '</div><div class="p">' + (s.phi > 0 ? '<i style="width:' + (s.phi / mx * 100) + '%"></i>' : '') + '</div><span class="num" style="text-align:right">' + (s.phi >= 0 ? '+' : '') + (s.phi * 100).toFixed(1) + '</span></div>').join('');
  $('#xFoot').textContent = 'Probability of ' + nm(ex.cls) + ': ' + pc(ex.fb) + ' for normal operation → ' + pc(ex.fx) + ' for this window. Values in percentage points; they add up to the difference. Baseline: ' + (PHYS.n_baseline || '') + ' healthy sunny windows (' + PHYS.source.split('.')[0] + ').' + (ph.assessed ? '' : ' This window is in low light, so the decision does not rely on it.');
  $('#xPhys').textContent = ph.text;
  $('#xPt').innerHTML = ph.assessed ? [['Irradiance · temperature', ph.G.toFixed(0) + ' W/m² · ' + ph.T.toFixed(1) + ' °C'], ['Expected power (physics)', (ph.Pexp / 1000).toFixed(2) + ' kW'], ['Actual power', (ph.P / 1000).toFixed(2) + ' kW'], ['Performance ratio', pc(ph.pr)],
    ['String 1 · string 2 performance', pc(ph.pr1) + ' · ' + pc(ph.pr2)], ['Sunlight variability', pc(ph.cvG) + (ph.cvG > 0.1 ? ' (unstable)' : ' (stable)')], ['Anomaly score', w.ascore != null ? w.ascore.toFixed(3) + ' (limit ' + ANOM.thr.toFixed(3) + ')' : '–']].map(r => '<tr><td>' + r[0] + '</td><td class="num">' + r[1] + '</td></tr>').join('') : '<tr><td>Irradiance</td><td class="num">' + ph.G.toFixed(1) + ' W/m²</td></tr>';
  const tr = ['ML model: ' + nm(w.pred) + ' with ' + pc(w.conf, 0) + ' confidence (margin ' + pc(w.margin, 0) + ' over the runner-up).',
    ph.assessed ? 'Physics: ' + ph.verdict + ' signature – ' + (w.agree ? 'consistent with' : 'does not support') + ' ' + nm(w.pred) + '.' : 'Physics: not assessed in low light.',
    ph.assessed ? 'Weather: ' + ph.G.toFixed(0) + ' W/m², variability ' + pc(ph.cvG, 0) + '. Confidence needed: ' + pc(w.tau, 0) + '.' : null,
    w.ascore != null ? 'Anomaly detector: score ' + w.ascore.toFixed(2) + (w.anomaly ? ' – unusual pattern.' : ' – within known behaviour.') : null,
    'Decision: ' + E.STATUS[w.status].label + (ev ? ' → ' + ev.severity + ' severity, ' + ev.rec.priority + ' (' + ev.rec.when + ').' : '.')].concat(w.notes || []).filter(Boolean);
  $('#xTrail').innerHTML = tr.map(t => '<li>' + esc(t) + '</li>').join('');
  const f = v => Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3);
  $('#xFeat').innerHTML = '<tr><th>Input</th><th>This window</th><th>Normal</th><th>Effect</th></tr>' + ex.features.slice(0, 6).map(r => '<tr><td class="num">' + r.feature + '</td><td class="num">' + f(r.value) + '</td><td class="num">' + f(r.normal) + '</td><td class="num">' + (r.delta >= 0 ? '+' : '') + (r.delta * 100).toFixed(1) + ' pts</td></tr>').join('');
}

/* ---------- energy ---------- */
function renderEnergy(R) {
  const en = R.energy, s = settings();
  $('#enLead').textContent = 'Expected power comes from the PV equation P = P_STC × G/1000 × (1 + γ(T − 25 °C)), calibrated to this array (' + en.kwp.toFixed(2) + ' kWp, γ = ' + (PHYS.gamma * 100).toFixed(2) + ' %/°C). Loss is expected minus actual energy over the assessed windows.';
  $('#enCards').innerHTML = [[kwh(en.expKwh), 'expected energy'], [kwh(en.actKwh), 'actual energy'], [kwh(en.lostKwh) + ' · ' + pc(en.expKwh ? en.lostKwh / en.expKwh : 0), 'total shortfall', 1],
    [money(en.faultCost), 'cost of confirmed and probable faults'], [money(en.reviewCost), 'cost of losses that need review'], [money(en.annualCost) + '/yr', 'if this pattern lasted a year (' + kwh(en.annualKwh) + ')', 1]]
    .map(c => '<div class="card' + (c[2] ? ' hl' : '') + '"><b>' + c[0] + '</b><span>' + c[1] + '</span></div>').join('');
  C.lineChart($('#chPow'), {n: R.out.length, series: [{name: 'Expected', color: '#0F1E33', values: R.out.map(w => w.ph.assessed ? w.ph.Pexp / 1000 : NaN)}, {name: 'Actual', color: '#F5B700', values: R.out.map(w => w.ph.P / 1000)}],
    yMin: 0, yFmt: (v, t) => t ? v.toFixed(2) + ' kW' : v.toFixed(1), xFmt: i => R.tsAll ? new Date(R.tsAll[R.out[i].e]).toLocaleDateString([], {month: 'short', day: 'numeric'}) : 'W' + (i + 1), xTip: i => 'Window ' + (i + 1) + ' · ' + winTime(i) + ' · ' + E.STATUS[R.out[i].status].label});
  const rows = [['Confirmed and probable faults', en.faultKwh, '#d63b3b'], ['Needs review / unknown', en.reviewKwh, '#F5B700'], ['Normal windows (model tolerance)', en.otherKwh, '#9AA7B8']];
  const rows2 = Object.entries(en.byClass).filter(([k, v]) => v > 0).map(([k, v]) => [+k === 0 ? 'Unexplained power loss' : nm(+k), v, +k === 0 ? '#8A96A8' : COL[k]]).sort((a, b) => b[1] - a[1]);
  const mx = Math.max(1e-9, ...rows.concat(rows2).map(r => r[1]));
  const bars = rs => rs.map(r => '<div class="bar" style="grid-template-columns:200px 1fr 130px"><span><i class="sw" style="background:' + r[2] + '"></i>' + r[0] + '</span><div class="t"><i style="width:' + r[1] / mx * 100 + '%;background:' + r[2] + '"></i></div><span class="num">' + kwh(r[1]) + ' · ' + money(r[1] * en.tariff) + '</span></div>').join('');
  $('#enBars').innerHTML = '<p class="mut sm" style="margin:0">By decision</p>' + bars(rows) + (rows2.length ? '<p class="mut sm" style="margin:12px 0 0">By fault type (faults and review windows)</p>' + bars(rows2) : '');
  $('#enAss').innerHTML = [['Tariff', s.currency + s.tariff + ' per kWh'], ['Time per sample', R.hasTs ? 'from timestamps' : s.dt + ' s'], ['Data covered', dur(en.seconds)], ['Array size', en.kwp.toFixed(2) + ' kWp' + (s.kwp > 0 ? ' (Settings)' : ' (calibrated)')], ['Yearly yield', s.yieldKwh + ' kWh per kWp'], ['Calibration', PHYS.source]].map(r => '<tr><td>' + r[0] + '</td><td class="sm">' + esc(r[1]) + '</td></tr>').join('');
}

/* ---------- maintenance ---------- */
function renderMaint(R) {
  const T = R.trends, sl = T.fitPr.slope100 / 100;
  C.lineChart($('#chPr'), {n: T.n, yFmt: (v, t) => t ? pc(v) : Math.round(v * 100) + '%', refs: [{y: 0.85, label: '85% action level'}],
    xFmt: k => R.tsAll ? new Date(R.tsAll[R.out[T.xs[k]].e]).toLocaleDateString([], {month: 'short', day: 'numeric'}) : 'W' + (T.xs[k] + 1), xTip: k => 'Window ' + (T.xs[k] + 1) + ' · ' + winTime(T.xs[k]),
    series: [{name: 'String 1', color: '#3E7CB1', values: T.pr1, width: 1.5}, {name: 'String 2', color: '#F5B700', values: T.pr2, width: 1.5},
      {name: 'Whole array', color: '#0F1E33', values: T.pr, points: true, r: 2.5}, {name: 'Trend', color: '#0F1E33', dash: [6, 5], values: T.xs.map(x => T.fitPr.intercept + sl * x), width: 2}]});
  $('#perT').innerHTML = '<tr><th>Period</th><th>Windows</th><th>Fault share</th><th>Healthy PR</th><th>Energy lost</th><th>Top fault</th></tr>' + T.periods.map(p => '<tr><td>' + p.k + ' <span class="mut sm">' + (R.tsAll ? new Date(R.tsAll[p.from]).toLocaleDateString([], {month: 'short', day: 'numeric'}) + '–' + new Date(R.tsAll[p.to]).toLocaleDateString([], {month: 'short', day: 'numeric'}) : 'samples ' + p.from + '–' + p.to) + '</span></td><td class="num">' + p.windows + '</td><td class="num">' + pc(p.faultPct, 0) + '</td><td class="num">' + pc(p.prMedian) + '</td><td class="num">' + kwh(p.lostKwh) + '</td><td>' + (p.top == null ? '–' : '<i class="sw" style="background:' + (p.top === 0 ? '#8A96A8' : COL[p.top]) + '"></i>' + (p.top === 0 ? 'Unexplained loss' : nm(p.top))) + '</td></tr>').join('');
  const mx = Math.max(1, ...T.frequent.map(f => f.events));
  $('#freq').innerHTML = T.frequent.length ? T.frequent.map(f => '<div class="bar"><span><i class="sw" style="background:' + (f.cls === 0 ? '#8A96A8' : COL[f.cls]) + '"></i>' + (f.cls === 0 ? 'Unexplained loss' : nm(f.cls)) + '</span><div class="t"><i style="width:' + f.events / mx * 100 + '%;background:' + (f.cls === 0 ? '#8A96A8' : COL[f.cls]) + '"></i></div><span class="num">' + f.events + ' event' + (f.events > 1 ? 's' : '') + '</span></div>').join('') : '<p class="mut">No fault events.</p>';
  const ord = {P1: 0, P2: 1, P3: 2}, groups = {};
  R.events.forEach(e => { const k = e.cls + '|' + e.string + '|' + e.severity; (groups[k] = groups[k] || []).push(e); });
  const plan = Object.values(groups).map(g => ({e: g.reduce((a, b) => b.score > a.score ? b : a), n: g.length, kwh: g.reduce((s, e) => s + e.lossKwh, 0)})).sort((a, b) => ord[a.e.rec.priority] - ord[b.e.rec.priority] || b.kwh - a.kwh);
  $('#plan').innerHTML = plan.length ? plan.map(p => '<li>' + sevChip(p.e.severity, p.e.rec.priority) + ' <b>' + esc(p.e.rec.title) + '</b> – ' + esc(p.e.name) + ' on ' + p.e.rec.target + ' · ' + p.n + ' event' + (p.n > 1 ? 's' : '') + ', ' + kwh(p.kwh) + ' lost, ' + pc(p.e.conf, 0) + ' confidence' + (p.e.review ? ' · <span class="chip st-review">verify first</span>' : '') + '<ol>' + p.e.rec.steps.map(s => '<li>' + esc(s) + '</li>').join('') + '</ol></li>').join('') : '<li>No action needed. Continue routine monitoring and cleaning.</li>';
  renderHistory();
}
function renderHistory() {
  const h = history();
  C.lineChart($('#chHist'), {n: h.length, yFmt: (v, t) => t ? pc(v) : Math.round(v * 100) + '%', refs: [{y: 0.85, label: '85%'}], xFmt: i => new Date(h[i].date).toLocaleDateString([], {month: 'short', day: 'numeric'}),
    xTip: i => h[i].file + ' · ' + new Date(h[i].date).toLocaleString(), series: [{name: 'Median healthy PR', color: '#0F1E33', values: h.map(x => x.prMedian)}, {name: 'Median healthy PR', color: '#0F1E33', values: h.map(x => x.prMedian), points: true, r: 4, noTip: true}]});
  $('#histT').innerHTML = '<tr><th>Date</th><th>File</th><th>Windows</th><th>Events</th><th>Fault share</th><th>Healthy PR</th><th>Energy lost</th></tr>' + h.slice().reverse().map(x => '<tr><td class="sm">' + new Date(x.date).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'}) + '</td><td class="sm">' + esc(x.file) + '</td><td class="num">' + x.windows + '</td><td class="num">' + x.events + (x.high ? ' (' + x.high + ' high)' : '') + '</td><td class="num">' + pc(x.faultPct, 0) + '</td><td class="num">' + pc(x.prMedian) + '</td><td class="num">' + kwh(x.lostKwh) + '</td></tr>').join('');
}
$('#clrH').onclick = () => { if (confirm('Delete all saved analyses from this browser?')) { localStorage.removeItem(HKEY); if (LAST) saveHistory(LAST); renderHistory(); } };

/* ---------- model ---------- */
function perClass(cm) { return cm.map((r, i) => { const tp = r[i], col = cm.reduce((s, x) => s + x[i], 0), row = r.reduce((a, b) => a + b, 0), p = col ? tp / col : 0, rc = row ? tp / row : 0; return {label: i, precision: p, recall: rc, f1: p + rc ? 2 * p * rc / (p + rc) : 0, support: row}; }); }
function renderModel() {
  const m = META.metrics || {}, V = META.validation;
  $('#mc').innerHTML = [[pc(m.accuracy, 2), 'accuracy (random split)'], [m.macro_f1.toFixed(4), 'macro F1'], [META.n_trees, 'trees, ' + META.feature_columns.length + ' features'], [Object.keys(META.labels).length + ' + 1', 'classes + unknown anomaly']].concat(V ? [[V.best, 'best on independent validation']] : []).map(c => '<div class="card"><b>' + c[0] + '</b><span>' + c[1] + '</span></div>').join('');
  $('#layers').innerHTML = '<tr><th>Layer</th><th>What it does</th><th>Details</th></tr>' + [
    ['1. XGBoost classifier', 'Classifies each 64-sample window into 5 classes', META.n_trees + ' trees, 48 window statistics of 12 signals'],
    ['2. PV physics model', 'Expected power from irradiance and temperature; checks string voltage and current balance', (PHYS.p_stc / 1000).toFixed(2) + ' kWp, γ ' + (PHYS.gamma * 100).toFixed(2) + ' %/°C (' + PHYS.gamma_source + '); ' + PHYS.source],
    ['3. Weather-aware filter', 'Separates cloud-driven power changes from faults; skips low light', 'Low light below ' + PHYS.g_min + ' W/m²; unstable sky above 10% irradiance variability'],
    ['4. Isolation Forest', 'Flags operating patterns outside the training data', ANOM ? ANOM.trees.length + ' trees on 10 physics features, limit ' + ANOM.thr.toFixed(3) + '; ' + ANOM.source : 'not loaded (data/anomaly.json missing)'],
    ['5. Adaptive confidence', 'Confirmed, probable or needs review; stricter in poor sunlight', 'Confident ≥ ' + Math.round(settings().tauHigh * 100) + '%, review < ' + Math.round(settings().tauLow * 100) + '%, +5 pts in weak or unstable sunlight'],
    ['6. SHAP explainer', 'Exact Shapley values over 12 signals per window', '4,096 model evaluations per explanation, in the browser']].map(r => '<tr><td><b>' + r[0] + '</b></td><td class="sm">' + r[1] + '</td><td class="sm">' + esc(r[2]) + '</td></tr>').join('');
  const opts = [{name: 'XGBoost (deployed, random split)', cm: META.confusion, pcl: META.per_class || perClass(META.confusion)}];
  if (V) {
    $('#valNote').textContent = 'Independent validation: ' + V.method + ' (' + V.n_test.toLocaleString() + ' test windows)';
    $('#cmp').innerHTML = '<tr><th>Model</th><th>Accuracy</th><th>Balanced acc.</th><th>Precision</th><th>Recall</th><th>Macro F1</th><th>Train time</th></tr>' + V.results.map((r, i) => '<tr><td>' + r.model + (i === 0 ? ' <span class="badge ok">best</span>' : '') + '</td><td class="num">' + pc(r.accuracy, 2) + '</td><td class="num">' + pc(r.balanced_accuracy, 2) + '</td><td class="num">' + pc(r.precision_macro, 2) + '</td><td class="num">' + pc(r.recall_macro, 2) + '</td><td class="num">' + r.macro_f1.toFixed(4) + '</td><td class="num">' + r.fit_sec.toFixed(1) + ' s</td></tr>').join('');
    V.results.forEach(r => opts.push({name: r.model + ' (independent validation)', cm: r.confusion, pcl: r.per_class}));
  } else {
    $('#valNote').textContent = 'From the notebook run (random split). Run export_model_v2.py to add precision, recall and an independent validation.';
    $('#cmp').innerHTML = '<tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Weighted F1</th><th>Train + eval</th></tr>' + META.comparison.map((r, i) => '<tr><td>' + r.model + (i === 0 ? ' <span class="badge">top in notebook</span>' : '') + '</td><td class="num">' + pc(r.accuracy, 2) + '</td><td class="num">' + r.macro_f1.toFixed(4) + '</td><td class="num">' + (r.weighted_f1 != null ? r.weighted_f1.toFixed(4) : '–') + '</td><td class="num">' + (r.train_eval_sec != null ? r.train_eval_sec.toFixed(1) + ' s' : '–') + '</td></tr>').join('');
  }
  const sel = $('#cmSel'); sel.innerHTML = opts.map((o, i) => '<option value="' + i + '">' + o.name + '</option>').join('');
  const drawCm = i => { const o = opts[i], ks = Object.keys(META.labels);
    $('#cm').innerHTML = '<tr><th></th>' + ks.map(k => '<th title="' + nm(k) + '">' + (['Normal', 'Short', 'Degr.', 'Open', 'Shade'][k] || nm(k)) + '</th>').join('') + '</tr>' + o.cm.map((r, a) => { const s = r.reduce((x, y) => x + y, 0) || 1; return '<tr><th>' + nm(ks[a]) + '</th>' + r.map((v, b) => '<td class="num" style="background:rgba(' + (a === b ? '0,163,122' : '214,59,59') + ',' + Math.min(1, v / s * (a === b ? .6 : 6)) + ')">' + v + '</td>').join('') + '</tr>'; }).join('');
    $('#pcT').innerHTML = '<tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>' + o.pcl.map(r => '<tr><td><i class="sw" style="background:' + COL[r.label] + '"></i>' + nm(r.label) + '</td><td class="num">' + pc(r.precision, 1) + '</td><td class="num">' + pc(r.recall, 1) + '</td><td class="num">' + r.f1.toFixed(3) + '</td><td class="num">' + r.support + '</td></tr>').join(''); };
  sel.onchange = () => drawCm(+sel.value); drawCm(0);
  const sg = META.shap_global, top = sg ? sg.map(f => ({feature: f.feature, v: f.mean_abs_shap})) : META.top_features.map(f => ({feature: f.feature, v: f.importance}));
  $('#fiTitle').textContent = sg ? 'Global SHAP importance (mean |SHAP|)' : 'Most influential features (XGBoost gain)';
  const mx = Math.max(...top.map(f => f.v));
  $('#fi').innerHTML = top.slice(0, 12).map(f => '<div class="bar" style="grid-template-columns:150px 1fr 60px"><span class="num">' + f.feature + '</span><div class="t"><i style="width:' + f.v / mx * 100 + '%;background:#0F1E33"></i></div><span class="num">' + f.v.toFixed(3) + '</span></div>').join('');
  $('#modelNote').textContent = V ? 'The website runs the XGBoost model. ' + (V.best !== 'XGBoost' ? V.best + ' scored highest on independent validation; consider exporting it if the gap matters.' : 'It is also the best model on independent validation.') : 'These scores come from a random 20% split of overlapping windows, so neighbouring windows can appear in both training and test data. Treat them as an upper bound. export_model_v2.py adds a time-blocked validation where no test window shares samples with training.';
  $('#model').hidden = false;
}

/* ---------- business value ---------- */
function renderValue(R) {
  const ev = R ? R.events : [], pr = p => ev.filter(e => e.rec.priority === p).length, cnt = s => R ? R.out.filter(w => w.status === s).length : 0;
  const rows = [['Time-consuming manual data analysis', 'Automates initial screening of every window', R && R.out.length + ' windows screened in ' + (R.ms * R.out.length).toFixed(0) + ' ms'],
    ['Undetected panel degradation', 'Flags abnormal performance patterns and trends before they become faults', R && R.warnings.filter(w => w.level !== 'ok').length + ' early warnings · healthy PR ' + pc(R.trends.prMedian)],
    ['Difficult fault identification', 'Classifies fault type and the affected string, checked against physics', R && ev.length + ' fault events found'],
    ['Large amounts of historical data', 'Timeline, period comparison and saved history of every analysis', R && history().length + ' analyses saved in this browser'],
    ['Difficulty maintaining records', 'Downloadable CSV results and PDF maintenance report', R && 'PDF and CSV ready'],
    ['Uncertain model predictions', 'Shows confidence and sends uncertain results for manual verification', R && cnt('review') + cnt('anomaly') + ' windows flagged for verification'],
    ['Unknown cost of faults', 'Estimates energy and money lost from expected vs actual power', R && kwh(R.energy.lostKwh) + ' · ' + money(R.energy.cost) + ' in this file'],
    ['Limited maintenance staff and budget', 'Severity and priority (P1–P3) tell the team what to fix first', R && 'P1 ' + pr('P1') + ' · P2 ' + pr('P2') + ' · P3 ' + pr('P3')],
    ['False alarms on cloudy days', 'Weather-aware check separates cloud dips from real faults', R && cnt('weather') + ' windows explained by weather'],
    ['Black-box AI decisions', 'SHAP explanation and decision trail for every window', R && 'Per-window explanation available'],
    ['Faults the model never saw', 'Isolation Forest flags unknown operating patterns', R && cnt('anomaly') + ' unknown-pattern windows']];
  $('#valT').innerHTML = '<tr><th>Real-life problem</th><th>How Solar AI helps</th><th>' + (R ? 'In this analysis' : 'In your analysis') + '</th></tr>' + rows.map(r => '<tr><td>' + r[0] + '</td><td>' + r[1] + '</td><td>' + (r[2] || '<span class="mut">run an analysis</span>') + '</td></tr>').join('');
}

/* ---------- downloads ---------- */
$('#dl').onclick = () => { if (!LAST) return; const R = LAST;
  const hd = ['window', 'start_sample', 'end_sample', 'time', 'ml_prediction', 'ml_confidence', 'decision', 'final_class', 'severity', 'priority', 'event', 'irradiance', 'temperature', 'expected_kw', 'actual_kw', 'performance_ratio', 'physics_signature', 'anomaly_score', 'energy_lost_kwh', 'cost'].concat(Object.keys(META.labels).map(k => 'p_' + nm(k)));
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const rows = R.out.map((w, i) => { const ev = w.event ? R.events[w.event - 1] : null; return [i + 1, w.e - R.W + 1, w.e, R.tsAll ? new Date(R.tsAll[w.e]).toISOString() : '', nm(w.pred), w.conf.toFixed(4), E.STATUS[w.status].label, w.cls == null ? '' : nm(w.cls), w.severity || '', ev ? ev.rec.priority : '', w.event || '', w.ph.G.toFixed(1), w.ph.T.toFixed(1), w.ph.assessed ? (w.ph.Pexp / 1000).toFixed(3) : '', (w.ph.P / 1000).toFixed(3), w.ph.assessed ? w.ph.pr.toFixed(4) : '', w.ph.verdict || '', w.ascore != null ? w.ascore.toFixed(4) : '', w.lossKwh.toFixed(6), (w.lossKwh * R.energy.tariff).toFixed(4)].concat(w.p.map(v => v.toFixed(6))).map(q).join(','); });
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([hd.join(',') + '\n' + rows.join('\n')], {type: 'text/csv'})); a.download = 'solar_ai_inspection.csv'; a.click(); };
$('#pdf').onclick = async () => { if (!LAST) return; const b = $('#pdf'); b.disabled = true; b.textContent = 'Building report…';
  try { await window.SolarReport.build(LAST, {E, C, META, PHYS, ANOM, COL, nm, getExplain, winTime, kwh, money, dur, pc, settings: settings()}); }
  catch (e) { console.error(e); say('Could not build the PDF: ' + e.message, 1); }
  b.disabled = false; b.textContent = 'Download PDF report'; };

/* ---------- file input ---------- */
$('#sm').onclick = () => sample(); $('#simb').onclick = () => simMonth();
$('#f').onchange = e => { const f = e.target.files[0]; if (!f) return; if (!MODEL) { say('Model is not loaded yet.', 1); return; } f.text().then(t => run(t, f.name)); };
const dz = $('#dz'); ['dragenter', 'dragover'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.add('on'); }));
['dragleave', 'drop'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.remove('on'); }));
dz.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f && MODEL) f.text().then(t => run(t, f.name)); });

/* ---------- settings ---------- */
const dlg = $('#set');
function openSettings(e) { if (e) e.preventDefault(); const s = settings(); $('#sTar').value = s.tariff; $('#sCur').value = s.currency; $('#sDt').value = s.dt; $('#sKwp').value = s.kwp; $('#sY').value = s.yieldKwh; $('#sTh').value = Math.round(s.tauHigh * 100); $('#sTl').value = Math.round(s.tauLow * 100); dlg.showModal(); }
$('#openSet').onclick = openSettings; document.querySelectorAll('[data-open-settings]').forEach(a => a.onclick = openSettings);
dlg.addEventListener('close', () => { if (dlg.returnValue !== 'save') return;
  const v = (id, d) => { const x = parseFloat($(id).value); return Number.isFinite(x) ? x : d; }, th = v('#sTh', 90) / 100;
  localStorage.setItem(SKEY, JSON.stringify({tariff: v('#sTar', 8), currency: $('#sCur').value, dt: Math.max(0.01, v('#sDt', 1)), kwp: Math.max(0, v('#sKwp', 0)), yieldKwh: v('#sY', 1500), tauHigh: th, tauLow: Math.min(th - 0.01, v('#sTl', 60) / 100)}));
  renderModel(); rerun(); });

load();
})();
