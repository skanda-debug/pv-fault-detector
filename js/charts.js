/* Small canvas chart kit: line charts with crosshair tooltip, and the class timeline.
   draw* functions take a 2D context and a size so the PDF report can reuse them off-screen. */
(function (root) {
'use strict';
const INK = '#0F1E33', MUT = '#5B6B80', GRID = '#E3E9F1', FONT = "12px Manrope, system-ui, sans-serif";

function niceTicks(lo, hi, n) {
  if (!(hi > lo)) { hi = lo + 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
/* spec: {n, series:[{name,color,values,dash,width,points}], refs:[{y,label}], yFmt, xFmt, yMin, yMax} */
function layout(spec, w, h) {
  let lo = Infinity, hi = -Infinity;
  spec.series.forEach(s => s.values.forEach(v => { if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
  (spec.refs || []).forEach(r => { lo = Math.min(lo, r.y); hi = Math.max(hi, r.y); });
  if (spec.yMin != null) lo = Math.min(lo, spec.yMin); if (spec.yMax != null) hi = Math.max(hi, spec.yMax);
  if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
  const pad = (hi - lo) * 0.06 || 1; if (spec.yMin == null) lo -= pad; hi += pad;
  const ticks = niceTicks(lo, hi, 4); lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
  const L = 52, R = 12, T = 10, B = 26;
  return {lo, hi, ticks, L, R, T, B, X: i => L + (spec.n <= 1 ? 0 : i / (spec.n - 1)) * (w - L - R), Y: v => T + (1 - (v - lo) / (hi - lo)) * (h - T - B)};
}
function drawLine(g, w, h, spec, hover) {
  const Lo = layout(spec, w, h);
  g.clearRect(0, 0, w, h); g.font = FONT; g.textBaseline = 'middle';
  Lo.ticks.forEach(t => { const y = Lo.Y(t); g.strokeStyle = GRID; g.lineWidth = 1; g.beginPath(); g.moveTo(Lo.L, y); g.lineTo(w - Lo.R, y); g.stroke();
    g.fillStyle = MUT; g.textAlign = 'right'; g.fillText(spec.yFmt ? spec.yFmt(t) : t, Lo.L - 8, y); });
  g.textAlign = 'center'; g.textBaseline = 'top'; const nx = Math.min(6, spec.n);
  for (let k = 0; k < nx; k++) { const i = Math.round(k * (spec.n - 1) / Math.max(1, nx - 1)); g.fillStyle = MUT; g.fillText(spec.xFmt ? spec.xFmt(i) : i + 1, Math.min(w - 30, Math.max(Lo.L + 20, Lo.X(i))), h - Lo.B + 8); }
  (spec.refs || []).forEach(r => { const y = Lo.Y(r.y); g.strokeStyle = '#9AA7B8'; g.setLineDash([2, 4]); g.lineWidth = 1.5; g.beginPath(); g.moveTo(Lo.L, y); g.lineTo(w - Lo.R, y); g.stroke(); g.setLineDash([]);
    if (r.label) { g.fillStyle = MUT; g.textAlign = 'right'; g.textBaseline = 'bottom'; g.fillText(r.label, w - Lo.R - 2, y - 3); } });
  spec.series.forEach(s => {
    g.strokeStyle = s.color; g.lineWidth = s.width || 2; g.setLineDash(s.dash || []); g.lineJoin = 'round'; g.lineCap = 'round';
    if (s.points) { s.values.forEach((v, i) => { if (!Number.isFinite(v)) return; g.fillStyle = s.color; g.beginPath(); g.arc(Lo.X(i), Lo.Y(v), s.r || 2.5, 0, 7); g.fill(); }); }
    else { g.beginPath(); let pen = false; s.values.forEach((v, i) => { if (!Number.isFinite(v)) { pen = false; return; } const x = Lo.X(i), y = Lo.Y(v); pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true; }); g.stroke(); }
    g.setLineDash([]);
  });
  g.strokeStyle = '#B7C3D2'; g.lineWidth = 1; g.beginPath(); g.moveTo(Lo.L, h - Lo.B); g.lineTo(w - Lo.R, h - Lo.B); g.stroke();
  if (hover != null) { const x = Lo.X(hover); g.strokeStyle = INK; g.lineWidth = 1; g.beginPath(); g.moveTo(x, Lo.T); g.lineTo(x, h - Lo.B); g.stroke();
    spec.series.forEach(s => { const v = s.values[hover]; if (!Number.isFinite(v)) return; g.fillStyle = s.color; g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.arc(x, Lo.Y(v), 4.5, 0, 7); g.fill(); g.stroke(); }); }
  return Lo;
}
function lineChart(el, spec) {
  const cv = el.querySelector('canvas'), tip = el.querySelector('.ctip');
  let Lo = null, hv = null;
  const paint = () => { const d = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight; if (!w) return; cv.width = w * d; cv.height = h * d;
    const g = cv.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); Lo = drawLine(g, w, h, spec, hv); };
  cv.onmousemove = ev => { if (!Lo || spec.n < 1) return; const r = cv.getBoundingClientRect(), x = ev.clientX - r.left;
    const i = Math.max(0, Math.min(spec.n - 1, Math.round((x - Lo.L) / (r.width - Lo.L - Lo.R) * (spec.n - 1)))); hv = i; paint();
    const rows = spec.series.filter(s => !s.noTip && Number.isFinite(s.values[i])).map(s => '<span><i class="sw" style="background:' + s.color + '"></i>' + s.name + ': ' + (spec.yFmt ? spec.yFmt(s.values[i], true) : s.values[i]) + '</span>');
    tip.innerHTML = '<b>' + (spec.xTip ? spec.xTip(i) : spec.xFmt ? spec.xFmt(i) : 'Point ' + (i + 1)) + '</b>' + (rows.length ? rows.join('<br>') : 'no value');
    tip.style.display = 'block'; tip.style.left = Math.min(r.width - 80, Math.max(80, Lo.X(i))) + 'px'; tip.style.top = (Lo.T + 4) + 'px'; };
  cv.onmouseleave = () => { hv = null; tip.style.display = 'none'; paint(); };
  paint(); el._paint = paint; return {paint};
}
/* class timeline: top band = class colour, bottom band = decision status */
const STATUS_FILL = {confirmed: '#0F1E33', probable: '#7D8DA3', review: '#F5B700', anomaly: '#F5B700', weather: '#9FC3E6', lowlight: '#C9D2DE', normal: null};
function drawTimeline(g, w, h, out, colOf) {
  g.clearRect(0, 0, w, h); const top = Math.round(h * 0.68), gap = 2;
  out.forEach((v, i) => { const x0 = Math.floor(i / out.length * w), x1 = Math.floor((i + 1) / out.length * w), ww = Math.max(1, x1 - x0);
    g.fillStyle = colOf(v); g.fillRect(x0, 0, ww, top);
    const sf = STATUS_FILL[v.status]; if (sf) { g.fillStyle = sf; g.fillRect(x0, top + gap, ww, h - top - gap);
      if (v.status === 'anomaly' || v.status === 'review') { g.strokeStyle = '#0F1E33'; g.lineWidth = 1; g.beginPath(); for (let s = x0 - h; s < x1; s += 6) { g.moveTo(s, h); g.lineTo(s + (h - top), top + gap); } g.save(); g.rect(x0, top + gap, ww, h - top - gap); g.clip(); g.stroke(); g.restore(); } } });
}
root.SolarCharts = {drawLine, lineChart, drawTimeline, STATUS_FILL};
})(window);
