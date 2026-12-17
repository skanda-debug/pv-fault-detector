const {chromium}=require('playwright');const OUT=process.argv[2];
(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1280,height:900},deviceScaleFactor:1,acceptDownloads:true});
const errs=[];p.on('pageerror',e=>errs.push('pageerror '+e.message));p.on('console',m=>{if(m.type()==='error')errs.push('console '+m.text())});
await p.goto('http://127.0.0.1:8765/');await p.waitForSelector('#pb:not([hidden])',{timeout:20000});
console.log('badge:',await p.textContent('#pb'));console.log('status:',await p.textContent('#st'));
await p.click('#pp').catch(()=>{});await p.waitForTimeout(300);
await p.screenshot({path:OUT+'/1_top.png'});
for(const s of ['#res','#xai','#energy','#maint','#model','#value']){const el=await p.$(s);await el.screenshot({path:OUT+'/2_'+s.slice(1)+'.png'});}
const [d]=await Promise.all([p.waitForEvent('download',{timeout:30000}),p.click('#pdf')]);await d.saveAs(OUT+'/report_sample.pdf');console.log('pdf saved',d.suggestedFilename());
await p.click('#simb');await p.waitForTimeout(1500);console.log('sim status:',await p.textContent('#st'));
await p.click('#pp').catch(()=>{});
for(const s of ['#res','#energy','#maint']){const el=await p.$(s);await el.screenshot({path:OUT+'/3_sim_'+s.slice(1)+'.png'});}
const [d2]=await Promise.all([p.waitForEvent('download',{timeout:30000}),p.click('#pdf')]);await d2.saveAs(OUT+'/report_sim.pdf');
await p.click('#openSet');await p.fill('#sTar','10');await p.click('#sSave');await p.waitForTimeout(1500);console.log('after settings:',await p.textContent('#enCards'));
const [d3]=await Promise.all([p.waitForEvent('download'),p.click('#dl')]);await d3.saveAs(OUT+'/out.csv');
await p.setViewportSize({width:390,height:844});await p.goto('http://127.0.0.1:8765/');await p.waitForTimeout(2500);await p.click('#pp').catch(()=>{});await p.screenshot({path:OUT+'/4_mobile.png',fullPage:false});
console.log('ERRORS:',errs.length?errs.join('\n'):'none');await b.close();})();
