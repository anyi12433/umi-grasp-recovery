const {chromium}=require('playwright');
const {pathToFileURL}=require('url');
const path=require('path');
(async()=>{
 const browser=await chromium.launch({headless:true,channel:process.env.CHROME||'chrome'});
 try{
  const page=await browser.newPage({viewport:{width:1180,height:1250}});
  await page.goto(pathToFileURL(path.resolve('output/pdf/GraspRecovery.html')).href);
  await page.emulateMedia({media:'print'});
  await page.evaluate(()=>document.fonts.ready);
  const checks=await page.evaluate(()=>[...document.querySelectorAll('.sheet')].map(s=>{
   const box=t=>s.querySelector(t).getBoundingClientRect();
   return {page:s.id,free:Math.round(box('.footer').top-box('.body').bottom),footer:Math.round(s.getBoundingClientRect().bottom-box('.footer').bottom),width:s.scrollWidth-s.clientWidth,missing:[...s.querySelectorAll('img')].filter(a=>!a.naturalWidth).length}
  }));
  console.table(checks);
  await page.pdf({path:'output/pdf/GraspRecovery.pdf',printBackground:true,preferCSSPageSize:true,tagged:true,outline:true});
  if(checks.some(c=>c.footer<35||c.free<8||c.missing||c.width>1))process.exitCode=1;
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
