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

const data={"hand":[[0.5,0.5],[0.06896551724137931,0.9310344827586207]],"equal":[[0.2,0.8],[0.2,0.8]],"trace":[[0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333],[0.17996750723196658,0.08268505519772085,0.13027629229849727,0.10622867782391474,0.0953873949434938,0.10119942614348304,0.08473468196722239,0.05742121579906296,0.05130053189061275,0.03808899270057728,0.03428248265976753,0.038427741343680794]],"trace_avg":[[0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333],[0.3109705731289488,0.07207718945216528,0.11470625361926337,0.09513308348513212,0.08059581652569667,0.08896055423480415,0.06562979841925479,0.044025699593686615,0.04065544798696195,0.02948081154123653,0.026426387162906864,0.03133838484994282]],"directional":[[0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333],[0.06034602335080111,0.07316624576177641,0.11019734891001157,0.10878178551247997,0.1389276641187994,0.07928714065712446,0.09471045333853356,0.07003832641613685,0.056176936372364136,0.059393808200304606,0.06454658987736477,0.08442767748430316]],"isolated":[[0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333,0.08333333333333333],[0.06366809788825634,0.07425900099902634,0.13614838566408796,0.09668911236275651,0.07758743504656966,0.10101513660275303,0.09153653756520666,0.07721842509068778,0.06984262991324255,0.06565844871126802,0.06631037851679618,0.08006641163934904]]};
const handB=Math.log2(1+Math.sqrt(29/5));
let cache={};
function render(){
 const profile=$('profile').value,[p,q]=data[profile];
 const hand=profile==='hand',equal=profile==='equal';
 const B=Math.abs(+$('width').value-handB)<1.e-6?handB:+$('width').value;
 const a=solve(p,q,B);
 const small=window.innerWidth<590;
 if(!cache[profile]){
  cache[profile]=Array.from({length:141},(_,j)=>{const b=.05+j*(7.95/140);return [b,solve(p,q,b).gain]});
 }
 let lim=a.limit>1e-10?a.limit*1.12:.1;
 const x=b=>72+(b-.05)*425/7.95,y=v=>158-145*v/lim;
 let parts=[],labelsize=small?21:15;
 for (const v of [0,lim*.4,lim*.8]){
  parts.push(lineSVG(72,y(v),497,y(v),'#fff3'),textSVG(63,y(v)+5,fmt(v,lim<.1?3:2),'end','#c7d9eb',labelsize));
 }
 for(const v of [1,2,3,4,5,6,7,8]){
  parts.push(lineSVG(x(v),158,x(v),163));
  if(!small||v%2===0)parts.push(textSVG(x(v),187,v,'middle','#d4e7fc',labelsize));
 }
 parts.push(lineSVG(72,y(a.limit),497,y(a.limit),'var(--second)',2,true),pathSVG(cache[profile].map(([b,v])=>[x(b),y(v)]),'var(--plot)',3.6));
 parts.push(lineSVG(x(B),y(a.gain),x(B),158,'#ffffff8c',1.8,true),circSVG(x(B),y(a.gain),6.7,'var(--plot)'));
 $('curve').innerHTML=parts.join('');
 set('profileLabel',$('profile').selectedOptions[0].textContent);
 set('livegain',fmt(a.gain,5));set('widthlabel',fmt(B,4)+' bits');
 $('width').setAttribute('aria-valuetext',fmt(B,4)+' bits');
 set('gain',fmt(a.gain,6));set('cost',fmt(a.cost,6));set('limit',fmt(a.limit,6));
 $('curve').setAttribute('aria-label','Uniform width '+fmt(B,4)+' bits. Modeled saving '+fmt(a.gain,6)+' bits per weight. High-rate limit '+fmt(a.limit,6)+'.');
 const table=p.map((v,i)=>'<tr><td>'+(hand||equal?i+1:i)+'</td><td>'+fmt(100*v,1)+'%</td><td>'+fmt(100*q[i],1)+'%</td><td class="positive">'+fmt(a.bits[i],3)+'</td><td>'+fmt(100*a.r[i],1)+'%</td></tr>');
 set('unit',hand||equal?'Layer':'Block');
 $('alloc').innerHTML=table.join('');
 $('binaryBar').style.width=(a.gain>1e-10?Math.max(0,Math.min(100,100*a.bin/a.gain)):0)+'%';
 $('categoricalBar').style.width=(a.gain>1e-10?Math.max(0,Math.min(100,100*a.cat/a.gain)):0)+'%';
 $('decomp').innerHTML='<strong>'+fmt(a.bin,6)+' binary</strong> + <strong>'+fmt(a.cat,6)+' weighted KL</strong> = '+fmt(a.gain,6)+' saved bits per weight. Values are rounded.';
 set('example',equal?'The layers differ in size, but their cost and sensitivity shares are equal. Both receive precisely the same width at every positive budget.':hand?'The two layers have equal size. The second carries 93.1% of the sensitivity and gets more bits. At this budget their optimal widths are '+fmt(a.bits[0],3)+' and '+fmt(a.bits[1],3)+' bits. The uniform reference needs '+fmt(B,4)+' bits per weight.':'Each transformer block holds the same number of eligible projection weights. For this profile, the modeled widths range from '+fmt(Math.min(...a.bits),3)+' to '+fmt(Math.max(...a.bits),3)+' bits. The estimated error is shared across all twelve blocks.');
}
function change(){ $('width').value=$('profile').value==='hand'?handB:4;render();}
$('profile').onchange=change;$('reset').onclick=()=>{$('profile').value='hand';change()};
$('width').oninput=render;
attachPlot('curve','width',.05,8,72,497,508,render);
window.addEventListener('resize',render);change();
