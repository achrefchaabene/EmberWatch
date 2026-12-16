const fs=require('node:fs');const vm=require('node:vm');const assert=require('node:assert/strict');
const html=fs.readFileSync('src/api/tunisia_map.html','utf8');const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
function element(){return {attrs:{},children:[],textContent:'',setAttribute(k,v){this.attrs[k]=v},append(v){this.children.push(v)},replaceChildren(){this.children=[]},addEventListener(){}}}
const nodes=Object.fromEntries(['#cells','#country','#status','#error','#toggle','#tip'].map(k=>[k,element()]));
const forecast={model:'fixture',source_date:'2025-08-15',forecast_for:'2025-08-16',threshold:.4,grid:{latitude:[36,35.75],longitude:[10,10.25]},probability_grid:[[.8,.2],[.1,.6]],eligible_mask:[[1,0],[1,1]],alert_mask:[[1,0],[0,1]],summary:{predicted_alert_cells:2}};
const boundary={type:'Polygon',coordinates:[[[9,35],[11,35],[11,37],[9,37],[9,35]]]};
vm.runInNewContext(script,{document:{querySelector:k=>nodes[k],createElementNS:()=>element()},fetch:async url=>({ok:true,json:async()=>url.includes('boundary')?boundary:forecast}),console});
setImmediate(()=>{assert.equal(nodes['#error'].textContent,'');assert.equal(nodes['#country'].children.length,1);assert.equal(nodes['#cells'].children.length,3);assert.match(nodes['#status'].textContent,/2025-08-16/);nodes['#toggle'].onclick();assert.equal(nodes['#cells'].children.length,2);nodes['#toggle'].onclick();assert.equal(nodes['#cells'].children.length,3);console.log('Map runtime: geographic cells, eligibility, date and alert filter passed')});
