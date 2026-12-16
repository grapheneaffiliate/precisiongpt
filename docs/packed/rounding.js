(() => {
 "use strict";
 const el = id => document.getElementById(id);
 const txt = (id,s) => {el(id).textContent=s;};
 function draw(){
   const p=Number(el("prob").value)/100, d=Number(el("gap").value);
   const lo=Math.expm1(d*p)/Math.expm1(d);
   const hi=1-Math.expm1(d*(1-p))/Math.expm1(d);
   const w=(p-lo)/(hi-lo),pct=v=>(100*v).toFixed(2)+"%";
   const phi=x=>Math.log(Math.sinh(x/2)/(x/2));
   const r=phi(d)-p*phi(d*p)-(1-p)*phi(d*(1-p));
   const k=x=>p*Math.log(p/x)+(1-p)*Math.log((1-p)/(1-x));
   const err=Math.max(Math.abs(r-k(lo)),Math.abs(r-k(hi)));
   txt("probText",Math.round(p*100)+"%");
   txt("gapText",d.toFixed(4));
   txt("lowValue",pct(lo));txt("hiValue",pct(hi));
   txt("lowWeight",pct(1-w));txt("hiWeight",pct(w));
   txt("meanValue",pct((1-w)*lo+w*hi));txt("risk",r.toFixed(6));
   txt("roundLaws",err<1e-10 ? "The two losses match the formula to ten decimal places." : "Inspect the calculation in the paper.");
   el("probPoint").style.left=pct(p);el("low").style.left=pct(lo);el("high").style.left=pct(hi);
   el("spread").style.left=pct(lo);el("spread").style.width=pct(hi-lo);
   el("prob").setAttribute("aria-valuetext",pct(p));el("gap").setAttribute("aria-valuetext",d.toFixed(4));
 }
 ["prob","gap"].forEach(k=>el(k).addEventListener("input",draw));
 el("reset").addEventListener("click",()=>{
   el("prob").value=50;el("gap").value=2*Math.log(3);draw();
 });
 draw();
 const base="https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/research/v11/";
 const svg="http://www.w3.org/2000/svg";
 const fmt=n=>n.toLocaleString("en-US");
 function node(parent,name,attrs,s) {
   const n=document.createElementNS(svg,name);
   Object.keys(attrs).forEach(key=>n.setAttribute(key,attrs[key]));
   if(s!==undefined)n.textContent=s;
   el(parent).appendChild(n);return n;
 }
 const model=el("panel"), type=el("flavor"), pick=el("case"), cap=el("kCap");
 function load(){
   pick.replaceChildren();
   window.recordsData[model.value].items.forEach((v,i)=>{
     pick.add(new Option("Context "+(i+1),String(i)));
   });show();
 }
 function show(){
   const key=model.value, ar=window.recordsData[key], chosen=Number(pick.value), which=type.value;
   const levels=which==="levels";
   const group=ar.items.map(t=>t[which]), sample=group[chosen],count=group.length;
   const v=group.map(t=>levels?t:t.hi/t.lo),mark=levels?Number(cap.value):1;
   const X=j=>80+416*j/(count-1);
   const peak=levels?Math.max(...v):1;
   const lim=levels?Math.ceil(peak/512)*512:1;
   const Y=r=>levels?202-183*r/lim:20-60*Math.log10(r);
   const color="#994116", axis="#526b70";
   el("scGrid").replaceChildren();el("scData").replaceChildren();
   el("boundFields").hidden=levels;el("threshold").hidden=!levels;
   txt("chartTitle",levels?"Fewest values needed to match the stored prediction":"Packet ceiling / shared-table floor · log scale");
   txt("scTitle",levels?"Minimum table size across contexts":"Bound ratio across contexts");
   txt("scDesc",levels?"Each dot is the smallest table that can match or improve on the deterministic packet. Points above the selected size favor the packet.":"Values below 100% show strict separation from every shared 256-value table. The ring marks the chosen context.");
   const labels=levels?[0,lim/2,lim]:[.001,.01,.1,1];
   labels.forEach(t=>{
     node("scGrid","path",{d:"M70 "+Y(t)+"H506",stroke:"#bed1cc","stroke-width":"1.3"});
     node("scGrid","text",{x:60,y:Y(t)+6,"text-anchor":"end",fill:axis},levels?fmt(t):fmt(100*t)+"%");
   });
   node("scGrid","path",{d:"M70 "+Y(mark)+"H506",stroke:color,"stroke-width":"1.6","stroke-dasharray":"6 4"});
   if(!levels)node("scGrid","text",{x:505,y:Y(1)-9,"text-anchor":"end",fill:color},"Equal bounds");
   for(let j of [0,count/4-1,count/2-1,count*3/4-1,count-1]){
     node("scGrid","text",{x:X(j),y:232,"text-anchor":"middle",fill:axis},String(j+1));
   }
   const yes=h=>levels?h>mark:h<mark;
   for(let j=0;j<count;j++){
     const h=v[j],x=X(j),y=Y(h);
     const m=node("scData","circle",{cx:x,cy:y,r:3.65,fill:yes(h)?"#158772":color,"fill-opacity":.88});
     const label=document.createElementNS(svg,"title");label.textContent="Context "+(j+1)+" · "+(levels?fmt(h)+" values":(100*h).toFixed(3)+"%");m.appendChild(label);
     m.addEventListener("click",()=>{pick.value=String(j);show();});
   }
   node("scData","circle",{cx:X(chosen),cy:Y(v[chosen]),r:8.1,stroke:"#0e3234","stroke-width":"2.8",fill:"none","pointer-events":"none"});
   txt("recordKey","Context "+(chosen+1)+" of "+count+" · "+fmt(ar.bytes)+" bytes");
   el("verdict").style.color=yes(v[chosen])?"var(--jade)":"var(--rust)";
   const t=String(chosen).padStart(3,"0");
   if(levels){
     cap.max=String(lim);txt("kValue",fmt(mark));
     cap.setAttribute("aria-valuetext",fmt(mark)+" table values");
     txt("verdict",fmt(sample)+" values");
     txt("description","A shared table can match this deterministic record with "+fmt(sample)+" values. With "+fmt(sample-1)+" or fewer, it must do worse.");
     txt("panelNote","With "+fmt(mark)+" values, the packet wins on "+v.filter(yes).length+" of "+count+" contexts. The dashed line marks the size you chose.");
     el("raw").href=base+"inverse/data/"+key+"/"+t+".npz";
     txt("raw","Download the threshold proof ↓");
   }else{
     const upper=sample.hi,lower=sample.lo;
     txt("verdict",upper<lower?"Certified":"Inconclusive");
     const human=x=>Number((x*1e6).toPrecision(6)).toString();
     txt("upper",human(upper));txt("lower",human(lower));txt("real",human(sample.real));
     txt("measuredName",which==="det"?"Measured KL":"KL of one draw");
     txt("description",which==="det"?"The upper bound covers this decoded record. The file includes the relabeled source and packet.":"The upper bound covers every allowed draw. The file contains one draw with token IDs relabeled.");
     el("raw").href=base+(which==="det"?"norm/data/"+key+"/proof-"+t+".npz":"phase/data/"+key+"/sample-"+t+".pgr");
     txt("raw","Download this record ↓");
     const cohort=ar[which];
     txt("panelNote",cohort.n+" of "+count+" certified. The ratio of mean bounds is "+cohort.r.toFixed(4)+" with a paired 95% interval of "+cohort.ci[0].toFixed(4)+" to "+cohort.ci[1].toFixed(4)+".");
   }
 }
 if(window.recordsData){
   if(window.recordsData.gpt2.items[0].levels)type.add(new Option("Smallest matching table","levels"));
   model.addEventListener("change",()=>{cap.value=256;load();});
   pick.addEventListener("change",show);type.addEventListener("change",show);cap.addEventListener("input",show);load();
 }else{
   el("explorer").hidden=true;
 }
})();
