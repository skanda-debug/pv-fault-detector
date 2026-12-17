const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1280,height:900}});
const errs=[];p.on('pageerror',e=>errs.push(e.message));await p.goto(process.argv[2]);await p.waitForTimeout(3000);
await p.selectOption('#cmSel','3');await (await p.$('#model')).screenshot({path:process.argv[3]});console.log('errors',errs);await b.close();})();
