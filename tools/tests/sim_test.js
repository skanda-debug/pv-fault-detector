const fs=require('fs'),path=require('path'),E=require('../../js/engine.js');
const D=p=>path.join(__dirname,'../../data',p),J=p=>JSON.parse(fs.readFileSync(D(p)));
const ctx={META:J('meta.json'),MODEL:E.prepModel(J('model.json')),PHYS:J('physics.json'),ANOM:J('anomaly.json')};
const R=E.analyze(E.parseCSV(fs.readFileSync(D(process.argv[2]||'simulated_month.csv'),'utf8')),ctx,{dt:60});
const c={},s={};R.out.forEach(w=>{c[w.pred]=(c[w.pred]||0)+1;s[w.status]=(s[w.status]||0)+1});
console.log('windows',R.out.length,'ML',c,'status',s,'events',R.events.length);
console.log(R.events.slice(0,12).map(e=>`${e.name} ${e.status} ${e.severity} w${e.windows} loss${(e.lossFrac*100).toFixed(0)}%`).join(' | '));
console.log(R.warnings.map(w=>w.level+': '+w.title+' - '+w.text).join('\n'));
console.log('trend',R.trends.dPr.toFixed(3),R.trends.dPr2.toFixed(3),R.trends.fitPr.slope100.toFixed(4),'energy',R.energy.expKwh.toFixed(1),R.energy.lostKwh.toFixed(2),R.energy.faultKwh.toFixed(2));
