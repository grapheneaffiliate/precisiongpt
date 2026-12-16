"use strict";
// Offline computations for PrecisionGPT Field Meter 1. No network calls.
// Model hashes are generated from panel.hpp when the kit is assembled.
const pgHashes = __DIGESTS__;
const pgPairs={field:["signed","field"]};
const pgNames={signed:"Four matrices",field:"Four bases"};
const pgRequire = (good,msg) => { if (!good) throw new Error(msg); };
function pgParseLine(s,sep){
  const out=[];
  let quoted=false,word="";
  for(let j=0;j<s.length;j++){
    if(s[j]==='"'){
      if(quoted && s[j+1]==='"'){ word+='"';j++; }
      else quoted=!quoted;
    } else if(!quoted && s[j]===sep){ out.push(word.trim());word=""; }
    else word+=s[j];
  }
  pgRequire(!quoted,"Unclosed quote in input file.");
  out.push(word.trim());return out;
}
const pgLines=text=>text.replace(/^\ufeff/,"").trim().split(/\r?\n/).filter(v=>v.trim());
function pgFloat(s){
  pgRequire(typeof s==="string"&&s.trim()!==""&&Number.isFinite(Number(s)),"Missing or invalid measurement.");
  return Number(s);
}
function pgNs(s){
  pgRequire(/^\d+$/.test(s),"Invalid monotonic timestamp.");
  return BigInt(s);
}
function pgTime(date,clock,order){
  const a=date.match(/^(\d{1,4})[.\/-](\d{1,2})[.\/-](\d{1,4})$/);
  const t=clock.match(/^(\d{1,2}):(\d\d):(\d\d)(?:[.,](\d{1,6}))?\s*(AM|PM)?$/i);
  pgRequire(a&&t,"Unrecognized date or time. Use the original English HWiNFO CSV.");
  let y,m,d;
  if(a[1].length===4){y=+a[1];m=+a[2];d=+a[3];}
  else{y=+a[3];if(y<100)y+=2000;m=+(order==="mdy"?a[1]:a[2]);d=+(order==="mdy"?a[2]:a[1]);}
  let h=+t[1];
  if(t[5]){pgRequire(h>0&&h<=12,"Invalid AM/PM time.");h=h%12+(t[5].toUpperCase()==="PM"?12:0);}
  const value=Date.UTC(y,m-1,d,h,+t[2],+t[3],0);
  const z=new Date(value);
  pgRequire(z.getUTCFullYear()===y&&z.getUTCMonth()===m-1&&z.getUTCDate()===d&&h<24&&+t[2]<60&&+t[3]<60,
            "Check the log date order and local time.");
  // Interpret both files as wall-clock fields from the same computer.
  return value+Number("0."+(t[4]||"0"))*1000;
}
function pgSensor(csv,order){
  const lines=pgLines(csv);
  pgRequire(lines.length>3,"Sensor log is empty or too short.");
  const sep=[",",";","\t"].sort((a,b)=>lines[0].split(b).length-lines[0].split(a).length)[0];
  const names=pgParseLine(lines[0],sep);
  const indices=names.map((v,i)=>/^CPU Package Power\s*\[W\]$/i.test(v)?i:-1).filter(i=>i>=0);
  const a=names.findIndex(v=>v.toLowerCase()==="date"),b=names.findIndex(v=>v.toLowerCase()==="time");
  pgRequire(indices.length===1&&a>=0&&b>=0,"Need Date, Time and one CPU Package Power [W] column in the English log.");
  const times=[],watts=[];let done=false;
  const throttle=names.map((name,i)=>/thermal throttling/i.test(name)?i:-1).filter(i=>i>=0);
  const flags=[];
  const parseYes=v=>/^(yes|true|1)$/i.test(v||"");
  for(const line of lines.slice(1)){
    const row=pgParseLine(line,sep);
    if(row[a]===names[a]&&row[b]===names[b]){done=true;continue;}
    if(done){pgRequire(!/^\d/.test(row[a]||""),"Use a single contiguous HWiNFO session.");continue;}
    const t=pgTime(row[a]||"",row[b]||"",order);
    const w=pgFloat((row[indices[0]]||"").replace(",","."));
    pgRequire(w>=0&&w<100000&&(!times.length||t>times[times.length-1]),"Invalid watts, duplicate time, or backward clock.");
    times.push(t);watts.push(w);flags.push(throttle.some(i=>parseYes(row[i])));
  }
  return (s,e,pad)=>{
    pgRequire(times[0]<=s-pad&&times[times.length-1]>=e+pad,"Sensor log does not cover every test phase. Check date order and logging boundaries.");
    let estimate=0,lo=0,hi=0,maxInterval=0,n=0;
    for(let i=1;i<times.length;i++){
      const a=times[i-1],b=times[i];
      if(b<=s-pad)continue;if(a>=e+pad)break;
      const dt=b-a;
      pgRequire(!flags[i],"Thermal throttling was reported during a measured window. Let the machine cool and try again.");
      pgRequire(dt<=500,"Sensor gap exceeds 500 ms. Set HWiNFO polling and logging to 100 ms.");
      maxInterval=Math.max(maxInterval,dt);
      hi+=watts[i]*dt/1000;
      if(a>=s+pad&&b<=e-pad){lo+=watts[i]*dt/1000;n++;}
      estimate+=watts[i]*Math.max(0,Math.min(e,b)-Math.max(s,a))/1000;
    }
    pgRequire(estimate>0&&n>=3,"A phase has fewer than three fully contained samples or no observed power. Use E mode and 100 ms logging.");
    return {estimate,lo,hi,maxInterval};
  };
}
function pgPanel(text,external=null,pad=100){
  const lines=pgLines(text);
  if(lines.length!==97)return pgRead(text,external,pad,null);
  const header=lines[0];
  const one=pgRead(lines.slice(0,49).join("\n"),null,0,"single");
  const many=pgRead([header,...lines.slice(49)].join("\n"),external,pad,"long");
  pgRequire(one.rep===1&&many.rep>1&&!one.direct&&!many.direct,"Expected two external logging passes.");
  const fields=header.split(",");
  const get=(line,k)=>line.split(",")[fields.indexOf(k)];
  for(let j=1;j<=48;j++){
    pgRequire(get(lines[j],"output_sha256")===get(lines[j+48],"output_sha256"),"Outputs changed across passes.");
  }
  pgRequire(pgNs(get(lines[48],"end2_ns"))<pgNs(get(lines[49],"start0_ns")),"The two runs are out of order.");
  many.timing=one;
  return many;
}
function pgRead(text,external,pad,kind){
  const lines=pgLines(text);
  pgRequire(lines.length===5||lines.length===49,"Select a complete runs.csv with two or 24 prompt pairs.");
  const fields=lines[0].split(",");
  const protocol=["version","mode","pair","request","slot","model","sha256","bytes","threads","inputs","generated","repeats","domain","range_uj","max_watts"];
  for(let k=0;k<3;k++)protocol.push("start"+k+"_ns","e"+k+"_uj","end"+k+"_ns","epoch"+k+"_ms","local"+k);
  protocol.push("prefill_uj","cached_uj","output_sha256","logical_cpu_ids");
  pgRequire(lines[0]===protocol.join(","),"Select the original Field Meter runs.csv file.");
  const rows=lines.slice(1).map(v=>{
    const a=v.split(",");
    pgRequire(a.length===fields.length&&new Set(fields).size===fields.length,"Unexpected result columns.");
    return Object.fromEntries(fields.map((k,i)=>[k,a[i]]));
  });
  const ref=rows[0],small=rows.length===4,labels=pgPairs[ref.pair];
  pgRequire(Object.hasOwn(pgPairs,ref.pair)&&ref.version==="field-1","Choose runs.csv from Field Meter 1.");
  const rep=pgFloat(ref.repeats),direct=ref.domain!=="absent";
  pgRequire(Number.isInteger(rep)&&rep>0&&rep<=16,"Invalid phase repeat count.");
  pgRequire(!direct||!external,"A direct counter is already recorded. Remove the external sensor file.");
  pgRequire(!external||(Number.isFinite(pad)&&pad>=0&&pad<=1000),"Choose a timing allowance from 0 to 1000 ms.");
  const data=Object.fromEntries(labels.map(k=>[k,[]])),order=[1,0,1,1,0,1,0,0,1,0,0,1];
  let last=-1n,originNs,originUTC,localBase,maximumGap=0;
  for(let i=0;i<rows.length;++i){
    const r=rows[i],j=i>>1;
    for(const k of ["version","mode","pair","bytes","threads","inputs","generated","repeats","domain","range_uj","max_watts","logical_cpu_ids"])
      pgRequire(r[k]===ref[k],"Settings change inside the panel.");
    pgRequire(r.mode===(kind||(small?"check":"panel"))&&+r.request===j&&+r.slot===i%2&&r.model===labels[order[j>>1]^(j%2)^(i%2)],"Prompt pair or run order mismatch.");
    pgRequire(+r.threads===4&&+r.inputs===64&&+r.generated===32&&r.sha256===pgHashes[r.model]&&/^[0-9a-f]{64}$/.test(r.output_sha256)
       &&+r.bytes===205805888,"Model digest or inference settings differ from the protocol.");
    const s=[],e=[],raw=[],stamp=[];
    for(let k=0;k<3;k++){
      const from=pgNs(r["start"+k+"_ns"]),to=pgNs(r["end"+k+"_ns"]);
      pgRequire(from>last&&to>=from,"Check timestamps and row order.");
      if(originNs===undefined)originNs=from;
      last=to;s.push(Number(from-originNs));e.push(Number(to-originNs));
      raw.push(pgFloat(r["e"+k+"_uj"]));
      if(external){
        const ts=pgTime(...r["local"+k].split("T"),"ymd"),utc=pgFloat(r["epoch"+k+"_ms"]);
        if(originUTC===undefined){originUTC=utc;localBase=ts;}
        pgRequire(Math.abs(utc-originUTC-e[k]/1e6)<25&&Math.abs(ts-localBase-(utc-originUTC))<2,"Clock jump or time-zone change during the test.");
        stamp.push(ts);
      }
    }
    if(external)pgRequire(stamp[1]>stamp[0]&&stamp[2]>stamp[1],"Phase timestamps are too close.");
    const pre=(s[1]-e[0])/1e9,dec=(s[2]-e[1])/1e9,total=(s[2]-e[0])/1e9;
    const item={pre:pre/rep,dec:dec/rep,total:total/rep};
    if(direct){
      const limit=pgFloat(r.range_uj),watts=pgFloat(r.max_watts);
      const cores=r.logical_cpu_ids.split("+");
      pgRequire(/^package-\d+$/.test(r.domain)&&new Set(cores).size===4&&cores.length===4&&cores.every(v=>/^\d+$/.test(v))
          &&limit>0&&Number.isSafeInteger(limit)&&watts>0&&watts<100000,"The CPU package or wrap settings are missing.");
      const deltas=[];
      for(let k=0;k<2;k++){
        const cap=watts*(e[k+1]-s[k])/1000;
        const d=raw[k+1]-raw[k],delta=d<0?d+limit:d;
        pgRequire(raw.every(v=>Number.isSafeInteger(v)&&v>=0&&v<=limit)&&delta>0&&delta<=cap&&cap<limit/2&&
          delta===pgFloat(k?r.cached_uj:r.prefill_uj),"Bad counter delta or ambiguous wrap.");
        deltas.push(delta/1e6/rep);
      }
      item.input=deltas[0];item.decode=deltas[1];item.j=(item.input+item.decode)/32;
    }else{
      pgRequire(r.max_watts==="0"&&r.logical_cpu_ids===""&&raw.every(v=>v===-1)&&r.prefill_uj==="-1"&&r.cached_uj==="-1"&&r.range_uj==="0","Ambiguous missing meter data.");
      if(external){
        const [a,b,c]=[[0,1],[1,2],[0,2]].map(([l,u])=>external(stamp[l],stamp[u],pad));
        maximumGap=Math.max(maximumGap,c.maxInterval);
        item.input=a.estimate/rep;item.decode=b.estimate/rep;item.j=c.estimate/32/rep;
        item.lo=c.lo/32/rep;item.hi=c.hi/32/rep;
      }
    }
    data[r.model].push(item);
  }
  return {pair:ref.pair,labels,data,domain:ref.domain,small,rep,direct,external:!!external,pad,maximumGap};
}
function pgSummarize(p){
  const [A,B]=p.labels.map(k=>p.data[k]),n=A.length,power=p.direct||p.external;
  const sample=(a,ix)=>{
    let pre=0,dec=0,total=0,input=0,decode=0,j=0,low=0,high=0;const d=[];
    for(const i of ix){
      const v=a[i];pre+=v.pre;dec+=v.dec;total+=v.total;d.push(v.total);
      if(power){input+=v.input;decode+=v.decode;j+=v.j;}
      if(p.external){low+=v.lo;high+=v.hi;}
    }
    const z={prefill:pre/n*1000,cached:31*n/dec,throughput:32*n/total};
    if(p.rep===1)z.p95=pgQuantile(d.sort((a,b)=>a-b),.95)*1000;
    if(power)Object.assign(z,{input:input/n,decode:decode/n,decodeToken:decode/n/31,allJ:j/n});
    if(p.external)Object.assign(z,{lower:low/n,upper:high/n});
    return z;
  };
  const ix=Array.from({length:n},(_,i)=>i);
  const a=sample(A,ix),b=sample(B,ix);
  const keys=Object.keys(a).filter(k=>!["lower","upper"].includes(k));
  const ratio=Object.fromEntries(keys.map(k=>[k,b[k]/a[k]]));
  if(p.small)return {a,b,keys,ratio};
  // Preserve the two consecutive prompts with opposing orders as a single unit.
  let seed=149041;
  function random(){
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/4294967296;
  }
  const boot=Object.fromEntries(keys.map(k=>[k,[]]));
  for(let j=0;j<20000;j++){
    const ids=[];for(let u=0;u<n;u+=2){const m=2*Math.floor(random()*(n/2));ids.push(m,m+1);}
    const x=sample(A,ids),y=sample(B,ids);
    for(const k of keys)boot[k].push(y[k]/x[k]);
  }
  const ci={};
  for(const k of keys){const v=boot[k].sort((x,y)=>x-y);ci[k]=[pgQuantile(v,.025),pgQuantile(v,.975)];}
  if(p.timing){
    const z=pgSummarize(p.timing);
    for(const key of z.keys){
      if(!keys.includes(key))keys.push(key);
      a[key]=z.a[key];b[key]=z.b[key];ratio[key]=z.ratio[key];ci[key]=z.ci[key];
    }
    keys.sort((u,v)=>Number(u==="p95")-Number(v==="p95"));
  }
  return {a,b,keys,ratio,ci};
}
function pgQuantile(x,t){
  const rank=(x.length-1)*t,i=Math.floor(rank),f=rank-i;
  return (1-f)*x[i]+f*x[Math.min(x.length-1,i+1)];
}

