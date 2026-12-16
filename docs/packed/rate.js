'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const panels = window.rateStudy;
  if (!panels) return;
  const num = n => n.toLocaleString('en-US');
  const record = $('record'), source = $('source');
  const level = (n, bits, floor8) => {
    // floor8 is in 1e-8 bits/entry, with its lower endpoint certified.
    // Only 0.693147 < ln 2 < 0.693148 is needed for the visible floor.
    const den = BigInt(n) * 100000000n;
    const left = BigInt(n)*BigInt(floor8) - BigInt(bits)*100000000n;
    const factor = left >= 0n ? 693147n : 693148n;
    const total = den*15n*1000000n + 32n*left*factor;
    return total <= 0n ? 0 : Number(total*1000n/(den*15n*1000000n))/1000;
  };
  const opt = (n, k) => new Option('No. ' + String(n+1).padStart(2,'0'), String(k));
  for(let i=0;i<32;i++) record.add(opt(i,i));
  const tag = (x,y,t,anchor='middle',fill='#475e67') =>
    '<text x="'+x+'" y="'+y+'" fill="'+fill+'" text-anchor="'+anchor+'">'+t+'</text>';
  const seg = (x,y,a,b,c='#c4d8d4',w=1,extra='') =>
    '<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+c+'" stroke-width="'+w+'" '+extra+'/>';
  const circ = (x,y,c,r=6) =>
    '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="#fff" stroke-width="2"/>';
  const row = (a,b) => '<tr><th scope="row">'+a+'</th><td>'+b+'</td></tr>';
  const fmt = a => a.toExponential(3);
  const multiplier = v => v.toFixed(3)+'×';
  const panel = () => panels[source.value];
  const current = () => panel().records[Number(record.value)];
  function updateBudget() {
    const a=panel(), v=current(), n=a.n;
    const b=Math.floor(n*Number($('price').value)/100);
    const selected=b/n, actual=8*a.bytes/n, rate=v.r/1e8;
    const h=level(n,b,v.r), t=level(n,b+20,v.r);
    $('priceValue').textContent=(Number($('price').value)/100).toFixed(2);
    $('answer').innerHTML='<strong>'+(h>0?'≥ '+multiplier(h):'No positive floor')+'</strong>'+
      (h>0?'the packet KL upper endpoint, on average, for a code using at most '+num(b)+' bits in expectation.':'This bound gives no positive minimum at '+num(b)+' bits. It does not establish that a lossless code fits.');
    $('tail').textContent=t>0?'The chance of both fitting '+num(b)+' bits and reaching '+multiplier(t)+' the packet KL endpoint or less is at most 1 in 1,048,576.':'At this budget the 1-in-1,048,576 probability statement gives no positive loss threshold.';
    const x=v=>48+(v-5)*110, y=v=>239-35*v;
    const minLoss=b=>Math.max(0,1+(32*Math.LN2/15)*(rate-b));
    const start=y(minLoss(5)), xr=x(Math.min(8.4, rate+15/(32*Math.LN2))), yr=y(minLoss(8.4));
    const p='M48 '+start+'L'+xr+' '+yr;
    let svg=tag(48,15,'Relative KL (×)','start');
    for(let i=0;i<=6;i++){
      svg+=seg(x(5),y(i),x(8.4),y(i))+tag(31,y(i)+5,i,'end');
    }
    for(let i=5;i<=8;i++) svg+=tag(x(i),261,i);
    svg+=tag(237,281,'Expected bits per entry');
    svg+='<path d="'+p+'V239H48Z" fill="#b8e4d5" opacity=".82"/>';
    svg+='<path d="'+p+'" stroke="#007967" stroke-width="3.4" fill="none"/>';
    svg+=seg(x(selected),239,x(selected),y(minLoss(selected)),'#235657',1.8,'stroke-dasharray="5 4"');
    svg+=circ(x(selected),y(minLoss(selected)),'#007967');
    svg+=circ(x(actual),y(1),'#ae480e',7);
    svg+=tag(76,211,'Excluded','start','#19594c');
    svg+=tag(x(actual),y(1)-17,'PGR4','end','#8b3f12');
    $('chartLayer').innerHTML=svg;
    $('graphDesc').textContent='The selected budget is '+selected.toFixed(4)+' bits per entry. '+$('answer').textContent+' The actual packet uses '+actual.toFixed(5)+' bits per entry.';
  }
  function choose() {
    const a=panel(), v=current(), i=Number(record.value);
    const scale=Math.max(1,...a.records.map(r=>r.g/1e8));
    $('gapBars').innerHTML=a.records.map((u,k)=>'<span class="'+(i===k?'chosen':'')+'" style="height:'+(100*u.g/1e8/scale)+'%"></span>').join('');
    $('details').innerHTML=[
      row('Bytes stored',num(a.bytes)),row('Packet bits per entry',(a.bytes*8/a.n).toFixed(6)),
      row('Proven floor',(v.r/1e8).toFixed(8)), row('Gap at most',(v.g/1e8).toFixed(8)),
      row('PGR2 measured KL',fmt(v.b)),row('PGR4 measured KL',fmt(v.a))
    ].join('');
    $('bits').innerHTML=['Token paths','Radix digits',v.groups+' group headers','Tree flags','Padding','File header'].map((key,i)=>row(key,num(v.cost[i]))).join('')+row('Total bits',num(a.bytes*8));
    $('proofLink').href='https://github.com/grapheneaffiliate/precisiongpt/raw/refs/tags/v1.1.0/research/v11/orbit/data/'+source.value+'/proof-'+String(i).padStart(3,'0')+'.npz';
    $('checksum').textContent='SHA-256 '+v.digest;
    updateBudget();
  }
  function extreme(f) {
    const arr=panel().records.map(q=>q.g);
    record.value=String(arr.indexOf(f(...arr))); choose();
  }
  source.addEventListener('change',choose);
  record.addEventListener('change',choose);
  $('nearest').addEventListener('click',()=>extreme(Math.min));
  $('farthest').addEventListener('click',()=>extreme(Math.max));
  $('price').addEventListener('input',updateBudget);
  const pow = e => e.toExponential(2);
  function cube(){
    const n=2**Number($('count').value);
    const d=10**(Number($('tolerance').value)/10);
    const a=Math.log10(d*n*n), order=-Math.max(0,a/3);
    $('displayN').textContent=num(n);$('displayD').textContent=pow(d);
    $('valueG').textContent=(10**order).toPrecision(4);
    $('boundary').textContent='At this list size, 1 / n² is '+pow(1/(n*n))+'. The selected target is '+(a>0?'above it, on the inverse cube root.':'at or below it, on the constant part.');
    const x=t=>44+(t+6)*22.1, y=t=>26-t*38;
    let svg='';
    for (let h=0;h<=3;h++) svg+=seg(44,y(-h),x(11),y(-h))+tag(37,y(-h)+5,h===0?'1':('10'+['','⁻¹','⁻²','⁻³'][h]),'end');
    for(const [h,label] of [[-6,'10⁻⁶'],[-3,'10⁻³'],[0,'1'],[3,'10³'],[6,'10⁶'],[9,'10⁹']]) svg+=tag(x(h),186,label);
    svg+=seg(x(0),26,x(0),166,'#7d9994',1.6,'stroke-dasharray="3 4"');
    svg+=seg(x(-6),26,x(0),26,'#007967',3.6)+seg(x(0),26,x(11),y(-11/3),'#007967',3.6);
    svg+=seg(x(a),y(order),x(a),166,'#994116',1.7,'stroke-dasharray="5 4"')+circ(x(a),y(order),'#b95a25',7);
    svg+=tag(239,211,'n² × total KL target');
    $('cubeLayer').innerHTML=svg;
    $('curveDesc').textContent=$('boundary').textContent+' Order function '+$('valueG').textContent;
  }
  $('count').addEventListener('input',cube);
  $('tolerance').addEventListener('input',cube);
  choose();cube();
  document.querySelectorAll('.interactive').forEach(node=>node.hidden=false);
})();

