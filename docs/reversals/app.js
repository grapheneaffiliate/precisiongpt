'use strict';
const $ = id => document.getElementById(id);
const set = (id,s) => {$(id).textContent=s};
const fmt = (x,n=4) => Math.abs(x)<0.5*10**(-n)?(0).toFixed(n):x.toFixed(n).replace('-','−');
const pos = x => x>0?'+':'';
function solve(p,q,B) {
  // Quadratic distortion. Half-logit coordinate root u^3=(q/p) t^2 m (1-u)^2.
  const K=-Math.expm1(-Math.LN2*B),t=Math.expm1(Math.LN2*B);
  let m=K,u;
  for(let k=0;k<44;k++){
    u=p.map((pi,i)=>{
      const z=q[i]/pi*t*t*m;let lo=0,hi=1;
      for(let j=0;j<54;j++){
        const x=(lo+hi)/2;
        if(x*x*x<z*(1-x)*(1-x))lo=x;else hi=x;
      }
      return (lo+hi)/2;
    });
    const next=p.reduce((s,pi,i)=>s+pi*u[i],0);
    if(Math.abs(m-next)<5e-15*Math.max(.01,m)){m=next;break}
    m=next;
  }
  const r=p.map((pi,i)=>pi*u[i]/m),bits=u.map(v=>-Math.log1p(-v)/Math.LN2);
  const avg=fn=>p.reduce((s,pi,i)=>s+pi*fn(i,u[i]),0);
  const cost=avg(i=>bits[i]),bin=Math.max(0,avg((i,ui)=>ui*Math.log2(ui/K)+(1-ui)*Math.log2((1-ui)/(1-K))));
  const cat=Math.max(0,avg((i,ui)=>ui/2*Math.log2(r[i]/q[i])));
  const limit=Math.max(0,.5*avg(i=>Math.log2(p[i]/q[i])));
  return {cost,bin,cat,limit,bits,r,gain:Math.abs(B-cost)<1e-11?0:B-cost};
}
function chipSet(selected) {
  const el=$('chips');el.replaceChildren();
  for(let i=0;i<12;i++) {
    const item=document.createElement('span'),yes=selected.includes(i);
    item.textContent=i;item.className=yes?'on':'';
    item.title='Block '+i+(yes?' selected':' tied');
    item.setAttribute('aria-label',item.title);
    el.append(item);
  }
  el.setAttribute('aria-label','Selected blocks '+[...selected].sort((a,b)=>a-b).join(', '));
}
function chooseCount(n) {
  for(let i=1;i<=11;i++) $('cut').add(new Option(i+' of 12',i,false,i===n));
}
function textSVG(x,y,value,anchor='middle',fill='#d2dee9',size=15) {
  return '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+fill+'" font-size="'+size+'">'+value+'</text>';
}
function lineSVG(x,y,a,b,color='#ffffff35',width=1,dashed=false) {
  return '<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+color+'" stroke-width="'+width+'"'+(dashed?' stroke-dasharray="6 6"':'')+'/>';
}
function circSVG(x,y,r,c,outline='var(--night)') {
  return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="'+outline+'" stroke-width="2"/>';
}
function pathSVG(coords,color,width=3){
  return '<path d="M'+coords.map(c=>c.map(v=>v.toFixed(3)).join(' ')).join(' L')+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-linejoin="round" stroke-linecap="round"/>';
}
function attachPlot(id,range,min,max,x0,x1,w,render){
  // The range input is the accessible keyboard equivalent of scrubbing the plot.
  const plot=$(id);
  function apply(e) {
    let p=plot.createSVGPoint();p.x=e.clientX;p.y=e.clientY;
    let x=p.matrixTransform(plot.getScreenCTM().inverse()).x;
    const f=Math.min(1,Math.max(0,(x-x0)/(x1-x0)));
    $(range).value=min+f*(max-min);render();
  }
  plot.style.touchAction='pan-y';plot.style.cursor='crosshair';
  plot.onpointerdown=e=>{if(e.button!==0)return;plot.setPointerCapture(e.pointerId);apply(e)};
  plot.onpointermove=e=>{if(plot.hasPointerCapture(e.pointerId))apply(e)};
}

const data={"trace":{"1":{"sets":[[0]],"events":[],"optimal_indices":[0]},"2":{"sets":[[0,3]],"events":[],"optimal_indices":[0]},"3":{"sets":[[0,3,6]],"events":[],"optimal_indices":[0]},"4":{"sets":[[0,3,5,6]],"events":[],"optimal_indices":[0]},"5":{"sets":[[0,3,5,6,8]],"events":[],"optimal_indices":[0]},"6":{"sets":[[0,3,4,5,6,8],[0,3,5,6,8,11]],"events":[{"before":0,"after":1,"lo":10593919,"hi":10593924,"t_lo":"9535430994919/8796093022208","t_hi":"305133954763927/281474976710656","changes_winner":true}],"optimal_indices":[0,1]},"7":{"sets":[[0,3,4,5,6,8,11]],"events":[],"optimal_indices":[0]},"8":{"sets":[[0,2,3,4,5,6,8,11],[0,3,4,5,6,7,8,11],[0,3,4,5,6,8,9,11]],"events":[{"before":0,"after":1,"lo":15051725,"hi":15051730,"t_lo":"258757991947431/140737488355328","t_hi":"258758102904531/140737488355328","changes_winner":true},{"before":0,"after":2,"lo":19985391,"hi":19985396,"t_lo":"843285445771359/281474976710656","t_hi":"421642879082885/140737488355328","changes_winner":false},{"before":1,"after":2,"lo":29504755,"hi":29504760,"t_lo":"473584333163327/70368744177664","t_hi":"118396121060631/17592186044416","changes_winner":true}],"optimal_indices":[0,1,2]},"9":{"sets":[[0,2,3,4,5,6,7,8,11],[0,2,3,4,5,6,8,9,11],[0,3,4,5,6,7,8,9,11]],"events":[{"before":1,"after":2,"lo":15056505,"hi":15056510,"t_lo":"258890387924193/140737488355328","t_hi":"258890498918065/140737488355328","changes_winner":false},{"before":0,"after":2,"lo":19989895,"hi":19989900,"t_lo":"421818307838027/140737488355328","t_hi":"843636928167999/281474976710656","changes_winner":true},{"before":0,"after":1,"lo":29507045,"hi":29507050,"t_lo":"1894682679496367/281474976710656","t_hi":"118417705244317/17592186044416","changes_winner":false}],"optimal_indices":[0,2]},"10":{"sets":[[0,2,3,4,5,6,7,8,9,11],[0,3,4,5,6,7,8,9,10,11]],"events":[{"before":0,"after":1,"lo":60777648,"hi":60777653,"t_lo":"585330969433581/8796093022208","t_hi":"2341324537793017/35184372088832","changes_winner":true}],"optimal_indices":[0,1]},"11":{"sets":[[0,2,3,4,5,6,7,8,9,10,11]],"events":[],"optimal_indices":[0]}},"trace_avg":{"1":{"sets":[[0]],"events":[],"optimal_indices":[0]},"2":{"sets":[[0,3]],"events":[],"optimal_indices":[0]},"3":{"sets":[[0,3,5]],"events":[],"optimal_indices":[0]},"4":{"sets":[[0,2,3,5]],"events":[],"optimal_indices":[0]},"5":{"sets":[[0,2,3,4,5]],"events":[],"optimal_indices":[0]},"6":{"sets":[[0,1,2,3,4,5],[0,2,3,4,5,11]],"events":[{"before":0,"after":1,"lo":40602621,"hi":40602626,"t_lo":"137944579218777/8796093022208","t_hi":"4414227839199409/281474976710656","changes_winner":true}],"optimal_indices":[0,1]},"7":{"sets":[[0,1,2,3,4,5,6],[0,1,2,3,4,5,11]],"events":[{"before":0,"after":1,"lo":21596112,"hi":21596117,"t_lo":"976139600115637/281474976710656","t_hi":"122017493676171/35184372088832","changes_winner":true}],"optimal_indices":[0,1]},"8":{"sets":[[0,1,2,3,4,5,6,11],[0,1,2,3,4,5,8,11]],"events":[{"before":0,"after":1,"lo":37992406,"hi":37992411,"t_lo":"227317067935033/17592186044416","t_hi":"3637074175310091/281474976710656","changes_winner":true}],"optimal_indices":[0,1]},"9":{"sets":[[0,1,2,3,4,5,6,8,11]],"events":[],"optimal_indices":[0]},"10":{"sets":[[0,1,2,3,4,5,6,7,8,11],[0,1,2,3,4,5,6,8,9,11]],"events":[{"before":0,"after":1,"lo":19850245,"hi":19850250,"t_lo":"104099793571761/35184372088832","t_hi":"208199664513945/70368744177664","changes_winner":true}],"optimal_indices":[0,1]},"11":{"sets":[[0,1,2,3,4,5,6,7,8,9,11]],"events":[],"optimal_indices":[0]}},"directional":{"1":{"sets":[[0]],"events":[],"optimal_indices":[0]},"2":{"sets":[[0,4]],"events":[],"optimal_indices":[0]},"3":{"sets":[[0,4,6]],"events":[],"optimal_indices":[0]},"4":{"sets":[[0,1,4,6]],"events":[],"optimal_indices":[0]},"5":{"sets":[[0,1,3,4,6]],"events":[],"optimal_indices":[0]},"6":{"sets":[[0,1,2,3,4,6],[0,1,3,4,6,9]],"events":[{"before":0,"after":1,"lo":61783553,"hi":61783558,"t_lo":"628234226245357/8796093022208","t_hi":"5025875225408899/70368744177664","changes_winner":true}],"optimal_indices":[0,1]},"7":{"sets":[[0,1,2,3,4,6,7],[0,1,2,3,4,6,9]],"events":[{"before":0,"after":1,"lo":528230,"hi":528235,"t_lo":"2624238673791/70368744177664","t_hi":"1312129473543/35184372088832","changes_winner":true}],"optimal_indices":[0,1]},"8":{"sets":[[0,1,2,3,4,6,7,9]],"events":[],"optimal_indices":[0]},"9":{"sets":[[0,1,2,3,4,6,7,8,9]],"events":[],"optimal_indices":[0]},"10":{"sets":[[0,1,2,3,4,5,6,7,8,9],[0,1,2,3,4,6,7,8,9,10]],"events":[{"before":0,"after":1,"lo":7658342,"hi":7658347,"t_lo":"12320739195645/17592186044416","t_hi":"197131960060043/281474976710656","changes_winner":true}],"optimal_indices":[0,1]},"11":{"sets":[[0,1,2,3,4,5,6,7,8,9,10]],"events":[],"optimal_indices":[0]}},"isolated":{"1":{"sets":[[3]],"events":[],"optimal_indices":[0]},"2":{"sets":[[3,6]],"events":[],"optimal_indices":[0]},"3":{"sets":[[3,5,6]],"events":[],"optimal_indices":[0]},"4":{"sets":[[0,3,5,6]],"events":[],"optimal_indices":[0]},"5":{"sets":[[0,3,4,5,6]],"events":[],"optimal_indices":[0]},"6":{"sets":[[0,3,4,5,6,7]],"events":[],"optimal_indices":[0]},"7":{"sets":[[0,1,3,4,5,6,7],[0,2,3,4,5,6,7]],"events":[{"before":1,"after":0,"lo":18581425,"hi":18581430,"t_lo":"738986090545297/281474976710656","t_hi":"184746593492821/70368744177664","changes_winner":true}],"optimal_indices":[1,0]},"8":{"sets":[[0,1,2,3,4,5,6,7]],"events":[],"optimal_indices":[0]},"9":{"sets":[[0,1,2,3,4,5,6,7,8]],"events":[],"optimal_indices":[0]},"10":{"sets":[[0,1,2,3,4,5,6,7,8,9]],"events":[],"optimal_indices":[0]},"11":{"sets":[[0,1,2,3,4,5,6,7,8,9,11]],"events":[],"optimal_indices":[0]}}};
const p=[40785,12199,45423,1593].map(x=>x/1e5);
const q=[242,66507,354,32897].map(x=>x/1e5);
const a=v=>[v[0],v[1],v[2]+v[3]];
const b=v=>[v[0]+v[1],v[2],v[3]];
const pa=a(p),qa=a(q),pb=b(p),qb=b(q);
const tieBounds=[[1.1958794,1.1958799],[2.8172289,2.8172294],[3.5198193,3.5198198]];
function costs(B){
 const ca=solve(pa,qa,B).cost,cb=solve(pb,qb,B).cost;
 return {ca,cb,gap:(cb-ca)*1e6}
}
function gapAt(B){return costs(B).gap}
function selectionAt(profile,count,width){
 const rec=data[profile][count];
 let id=rec.optimal_indices[0],uncertain=false;
 const switches=rec.events.filter(e=>e.changes_winner);
 const events=switches.map(e=>{
  const left=rec.sets[e.before],right=rec.sets[e.after];
  if(width*1e7>=e.lo&&width*1e7<=e.hi)uncertain=true;
  if(width*1e7>e.hi)id=e.after;
  return {value:(e.lo+e.hi)*.5e-7,leave:left.filter(x=>!right.includes(x)),join:right.filter(x=>!left.includes(x))};
 });
 return {chosen:rec.sets[id],events,uncertain}
}
// RUN UI
const x=w=>58+(w-1)*438/3,y=g=>12+(450-g)*171/650;
const samples=Array.from({length:181},(_,i)=>{const w=1+i/60;return [x(w),y(gapAt(w))]});
const marks=tieBounds.map(([low,high])=>(low+high)/2);
function plot(){
 const B=+$('width').value,{ca,cb,gap}=costs(B);
 const unknown=tieBounds.some(([lo,hi])=>B>=lo&&B<=hi);
 const winner=unknown?'Tie range':gap>0?'A':'B';
 const lead=unknown?'Within a certified tie interval':'By '+fmt(Math.abs(gap),2)+' millionths of a bit per weight';
 set('winner',winner);set('ca',fmt(ca,6));set('cb',fmt(cb,6));set('w',fmt(B,2)+(B===1?' bit':' bits'));
 set('choice',unknown?winner:'Pair '+winner+' wins');set('lead',lead);
 document.querySelectorAll('#anchors button').forEach(button=>button.setAttribute('aria-pressed',(+button.dataset.b===B).toString()));
 const size=window.innerWidth<580?20:15,pieces=[];
 for(const v of [-200,0,200,400]){
   pieces.push(lineSVG(x(1),y(v),x(4),y(v),v===0?'#ddd4ff':'#ffffff2e',v===0?1.8:1,v===0),textSVG(48,y(v)+5,v<0?'−200':v,'end','#e2dff6',size));
 }
 for(const w of [1,2,3,4]){
   pieces.push(lineSVG(x(w),y(450),x(w),y(-200),'#ffffff28',1),textSVG(x(w),213,w,'middle','#e2dff6',size));
 }
 pieces.push(pathSVG(samples,'var(--plot)',3.6));
 for(const tie of marks)pieces.push(circSVG(x(tie),y(0),5.6,'var(--second)'));
 pieces.push(lineSVG(x(B),y(450),x(B),y(-200),'#e5ddffba',1.7,true),circSVG(x(B),y(gap),6.9,'#fff'));
 $('curve').innerHTML=pieces.join('');
 $('curve').setAttribute('aria-label','Cost of B minus cost of A across reference widths. It changes sign three times. At '+fmt(B,2)+' bits the difference is '+fmt(gap,2)+' millionths of a bit per weight.');
}
function showSets(){
 const width=+$('gptwidth').value;
 const {chosen,events,uncertain}=selectionAt($('profile').value,$('cut').value,width);
 set('gv',fmt(width,2)+(width===1?' bit':' bits'));
 chipSet(uncertain?[]:chosen);
 set('selection',uncertain?'The width is inside a tie interval.':'Selected blocks · '+chosen.join(', '));
 if(events.length){
   $('events').innerHTML='<h3>'+(events.length===1?'One change of winner':'Two changes of winner')+'</h3><ol>'+events.map(ev=>'<li>Near <strong>'+fmt(ev.value,5)+' bits</strong>, block '+ev.join.join(', ')+' replaces block '+ev.leave.join(', ')+'.</li>').join('')+'</ol>';
 }else $('events').innerHTML='<p class="note">The same set wins at every positive reference width for this profile and block count.</p>';
}
chooseCount(8);
$('width').oninput=plot;
attachPlot('curve','width',1,4,x(1),x(4),508,plot);
document.querySelectorAll('#anchors button').forEach(button=>button.onclick=()=>{$('width').value=button.dataset.b;plot()});
$('gptwidth').oninput=showSets;
$('cut').onchange=showSets;
$('profile').onchange=showSets;
$('change').onclick=()=>{$('profile').value='trace';$('cut').value='8';$('gptwidth').value='2';showSets()};
window.addEventListener('resize',plot);
plot();showSets();
