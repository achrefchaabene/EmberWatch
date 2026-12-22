const {chromium}=require('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1213-1200-0_26.1213.1200.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright');
const fs=require('fs');const path=require('path');const {pathToFileURL}=require('url');
(async()=>{
 const root=path.resolve(__dirname,'..');const folder=path.join(root,'artifacts/m5_usgs_review');
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1280,height:900}});const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.join(folder,'comparison.html')).href);
  await page.locator('#cameraImage').evaluate(im=>im.decode());
  const aligned=await page.locator('.map').evaluateAll(maps=>maps.every(m=>{
   const a=m.querySelector('img').getBoundingClientRect(),b=m.querySelector('svg').getBoundingClientRect();
   return Math.abs(a.width-b.width)<1&&Math.abs(a.height-b.height)<1;
  }));if(!aligned)throw Error('Map overlay stretches outside the basemap');
  if(await page.locator('#rows tr').count()!==3)throw Error('Missing official candidates');
  await page.locator('#target').selectOption('271368');
  await page.locator('#photo').click({position:{x:300,y:300}});
  if(!((await page.locator('#status').innerText()).startsWith('1 point')))throw Error('Click did not annotate');
  const point=await page.locator('#points circle').getAttribute('cx');
  if(!(Number(point)>=0&&Number(point)<3072))throw Error('Not original image coordinates');
  await page.locator('#reviewer').fill('AUTOMATED SOFTWARE CHECK ONLY');
  const wait=page.waitForEvent('download');await page.locator('#download').click();const dl=await wait;
  const stream=await dl.createReadStream();let csv='';for await(const chunk of stream)csv+=chunk.toString('utf8');
  for(const value of ['271368','pending_independent_review','unknown','EPSG:4269'])if(!csv.includes(value))throw Error('Draft provenance missing: '+value);
  await page.locator('#clear').click();
  if(await page.locator('#points circle').count())throw Error('Clear did not remove marker');
  await page.screenshot({path:path.join(folder,'comparison_desktop.jpg'),type:'jpeg',quality:65,fullPage:true});
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:path.join(folder,'comparison_mobile.jpg'),type:'jpeg',quality:55,fullPage:true});
  if(errors.length)throw Error(errors.join('; '));
  fs.writeFileSync(path.join(folder,'ui_checks.json'),JSON.stringify({date:'2026-12-15',
   official_rows:3,click_original_pixel_coordinates:true,draft_csv_metadata:true,clear_marker:true,
   map_overlay_matches_basemap_bounds:true,desktop_and_mobile_rendered:true,javascript_errors:errors,accepted_landmarks:0,
   note:'Automated click tested UI only; no landmark correspondence was accepted.'},null,2));
  console.log('USGS comparison: image click, draft CSV, clear, desktop/mobile and JS checks passed');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
