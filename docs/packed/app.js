(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const { pairs, row } = window.packedData;
  const pct = x => Math.abs(x*100).toFixed(2)+"%";
  const lower = x => pct(1-x)+(x<1?" lower":x>1?" higher":" difference");
  function plot(){
    const c=pairs[$("pair").value];
    const r=c.a/c.b, high=Math.max(c.a,c.b);
    $("baseName").textContent=c.base;
    $("newName").textContent=c.name;
    $("baseKL").textContent=c.b.toFixed(5);
    $("newKL").textContent=c.a.toFixed(5);
    $("baseWidth").style.width=c.b*100/high+"%";
    $("newWidth").style.width=c.a*100/high+"%";
    $("metric").textContent=c.panel+" · Mean KL in nats per prediction · "+c.bytes.toLocaleString("en-US")+" bytes each";
    $("delta").textContent=lower(r);
    $("interval").textContent=(c.adjust?"Adjusted 95% interval, ":"95% interval, ")+(c.hi<1?pct(1-c.hi)+" to "+lower(c.lo):lower(c.lo)+" to "+lower(c.hi));
    $("delta").parentNode.classList.toggle("neutral",c.hi>=1);
    $("comment").textContent=c.note;
  }
  $("pair").addEventListener("change",plot);
  plot();
  const names=["4/4","3/5","5/3"];
  const options=row.single.map(q=>q.map(BigInt));
  const edges=row.edges.map(([i,j,arr])=>[i,j,arr.map(v=>v.map(BigInt))]);
  const choice=new Array(12).fill(0);
  const buttons=choice.map((_,index)=>{
    const b=document.createElement("button");
    b.type="button";
    b.addEventListener("click",()=>{choice[index]=(choice[index]+1)%3;refresh();});
    $("pairs").appendChild(b);
    return b;
  });
  function evaluate(x){
    let total=0n;
    for(let i=0;i<12;i++)total+=options[i][x[i]];
    for(const [i,j,e] of edges)total+=e[x[i]][x[j]];
    return total;
  }
  const best=BigInt(row.minimum);
  const rowUnits=x=>x===0n?"0":(Number(x)/2**73).toExponential(7).replace("-", "−");
  function refresh(){
    for(let j=0;j<12;j++){
      const button=buttons[j],i=choice[j];
      button.className=["","right","left"][i];
      button.setAttribute("aria-label","Pair "+(j+1)+", "+names[i]+" bits. Change to "+names[(i+1)%3]+" bits");
      const lbl=document.createElement("span");
      lbl.textContent=String(j+1).padStart(2,"0");
      button.replaceChildren(lbl,document.createTextNode(names[i]));
    }
    const value=evaluate(choice);
    $("rowCost").textContent=rowUnits(value);
    $("status").textContent=value===best?
      "This is the unique optimum of the rounded row objective. Every pair still fits 36 bytes.":
      value===0n?"The starting row is the reference. Try choosing the widths separately, then load the exact minimum.":
      (value>0n?"Worse":"Better")+" than the starting row. The gap to the exact minimum is "+rowUnits(value-best)+".";
  }
  function set(x){choice.splice(0,12,...x);refresh();}
  $("flat").addEventListener("click",()=>set(new Array(12).fill(0)));
  $("isolated").addEventListener("click",()=>set(row.isolated));
  $("opt").addEventListener("click",()=>set(row.optimum));
  // Independent enumeration. Assigning a digit adds only edges to earlier
  // digits. BigInt keeps all 64+ bit costs exact up through comparison.
  const add=Array.from({length:12},()=>[]);
  for(const [i,j,v] of edges){
    if(i>j)add[i].push([j,v]);
    else add[j].push([i,[0,1,2].map(a=>[0,1,2].map(b=>v[b][a]))]);
  }
  $("brute").addEventListener("click",async()=>{
    $("brute").disabled=true;
    try{
      let count=0,min=null,ties=0,winner=null;
      const x=new Array(12).fill(0);
      function visit(i,cost){
        if(i===12){
          count++;
          if(min===null || cost<min){min=cost;winner=x.slice();ties=1;}
          else if(cost===min)ties++;
          return;
        }
        for(let a=0;a<3;a++){x[i]=a;visit(i+1,step(i,cost,a));}
      }
      function step(i,cost,a){
        let c=cost+options[i][a];
        for(const [j,v] of add[i])c+=v[a][x[j]];
        return c;
      }
      for(let n=0;n<27;n++){
        $("enumerated").textContent="Checking "+count.toLocaleString("en-US")+" of 531,441 …";
        await new Promise(f=>setTimeout(f,2));
        let cost=0n,i=n;
        for(let j=0;j<3;j++){x[j]=i%3;i=Math.floor(i/3);cost=step(j,cost,x[j]);}
        visit(3,cost);
      }
      if(count!==531441 || ties!==1 || min!==best || winner.some((a,i)=>a!==row.optimum[i]))throw new Error("Verification mismatch");
      set(winner);
      $("enumerated").textContent="Verified in this browser. All 531,441 assignments checked. Exactly one winner. Its integer cost is "+min.toString()+" before multiplying by 2⁻⁷³.";
    } catch(e) {
      $("enumerated").textContent="Verification failed. Check the downloadable integer table and independent Python verifier.";
      console.error(e);
    } finally {$("brute").disabled=false;}
  });
  refresh();
})();

// Sharp excess over the Chernoff center. All calculations are in nats.
(() => {
  const el = id => document.getElementById(id);
  const fmt = x => x && x<.00001 ? x.toExponential(4).replace("e-", "e−") : x.toFixed(8).replace(/0+$/, "").replace(/\.$/,"");
  function updateBound() {
    const R = +el("gr").value, x = R/2, B = 10 ** Number(el("gb").value);
    const H = Math.log(Math.sinh(x)/x), A = x/Math.tanh(x)-1, V = -Math.expm1(-H);
    const p = Math.min(1/V-1/H,-Math.expm1(-B)/(A*Math.exp(-B)+V));
    const worst = p*H+Math.log1p(-p*V), C = Math.log1p(p*A)-Math.log1p(-p*V);
    const a = [p/2 * Math.exp(x-H),1-p,p/2 * Math.exp(-x-H)].map(y=>y/(1+p*A)), b = [...a].reverse();
    const ell = [p/2,1-p,p/2], verify = ell.reduce((s,w,i)=>s+w*Math.log(w/a[i]),0)-C;
    if (Math.abs(verify-worst)>1.e-10||Math.abs(a.reduce((u,v)=>u+v,0)-1)>1.e-10||C>B+1.e-10) throw Error("Unverified extremizer");
    el("grv").textContent=R.toFixed(1);
    el("gbv").textContent=B.toPrecision(3)+" nats";
    el("gr").setAttribute("aria-valuetext",R.toFixed(1));
    el("gb").setAttribute("aria-valuetext",B.toPrecision(3)+" nats");
    el("excess").textContent=fmt(worst);
    el("witness").replaceChildren();
    const pct = y => y<.0001 ? (100*y).toPrecision(3)+"%" : (100*y).toFixed(3)+"%";
    for(let k=0;k<3;++k){
      const row=el("witness").insertRow();
      const key=document.createElement("th");key.scope="row";key.textContent=["First","Second","Third"][k];row.appendChild(key);
      for(const y of [a[k],b[k]])row.insertCell().textContent=pct(y);
    }
    el("gtxt").textContent="The best worst-case overstatement is "+fmt(C)+" nats. The explicit rule reaches "+fmt(C+worst)+" nats. Probabilities are rounded.";
  }
  ["gr","gb"].forEach(id=>el(id).addEventListener("input",updateBound));
  updateBound();
})();


(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const a = Math.log10(2), end = 5;
  // Compute L D/h^2 before multiplying by the vanishing minority mass.
  // This avoids rounding the state to rank one in the small-field tail.
  function scaled(L){
    const k=2*L, h2=Math.exp(-2*L), r=Math.sqrt(k*k+h2);
    const extra=h2/(r+k), tiny=Math.exp(-2*r);
    const f=1/(2*r*(r+k))+(k/r)*Math.exp(-2*L-2*extra)/(1+tiny);
    const g=h2/(1+h2*h2), p=f*h2, q=g*h2;
    const ll=x=>x===0?-1:Math.log1p(-x)/x;
    const logRatio=Math.log(f)+2*L+Math.log1p(h2*h2);
    return L*(f*logRatio+(1-p)*(f*ll(p)-g*ll(q)));
  }
  function precise(L){
    let k=2*L+6;
    for(let i=0;i<28;i++)k=2*L+2*Math.log(2*k);
    const h2=Math.exp(-2*L), r=Math.sqrt(k*k+h2);
    const small=Math.exp(-2*k);
    const f=1/(2*r*(r+k))+(k/r)*Math.exp(2*(L-r))/(1+Math.exp(-2*r));
    const g=Math.exp(2*(L-k))/(1+small), p=f*h2, q=g*h2;
    const ll=x=>x===0?-1:Math.log1p(-x)/x;
    const z=Math.log(f)+2*(k-L)+Math.log1p(small);
    return [L*(f*z+(1-p)*(f*ll(p)-g*ll(q))),L*(k-1)/(4*k*k)];
  }
  const x=t=>18+(t-a)*324/(end-a), y=d=>144-127*8*d;
  const pts=Array.from({length:301},(_,i)=>a+(end-a)*i/300);
  el("shape").setAttribute("d",pts.map((u,i)=>(i?"L":"M")+x(u).toFixed(3)+" "+y(scaled(10**u)).toFixed(3)).join(" "));
  function update(){
    const t=Number(el("logfield").value), L=10**t;
    const value=scaled(L), text=L.toLocaleString("en-US",{maximumFractionDigits:2});
    el("logl").textContent=text;
    el("logfield").setAttribute("aria-valuetext","L equals "+text);
    el("observed").textContent=value.toFixed(6);
    const [pair,law]=precise(L);
    el("refined").textContent=pair.toFixed(9);
    el("asymptotic").textContent=law.toFixed(9);
    el("moving").setAttribute("cx",x(t));
    el("moving").setAttribute("cy",y(value));
    el("vertical").setAttribute("d","M"+x(t)+" "+y(value)+"V144");
  }
  el("logfield").addEventListener("input",update);
  update();
})();

