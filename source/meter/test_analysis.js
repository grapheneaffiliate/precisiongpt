// Synthetic unit tests only. They never emit power traces or benchmark numbers.
// Run node test_analysis.js after python assemble.py.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const page=fs.readFileSync(path.join(__dirname,"Results.html"),"utf8");
const src=page.match(/<script>\n([\s\S]+?)<\/script>/)[1];
const context={};vm.createContext(context);vm.runInContext(src+"\nthis.params={pgPanel,pgSensor,pgSummarize,pgHashes,pgTime};",context);
const {pgPanel,pgSensor,pgSummarize,pgHashes,pgTime}=context.params;
const assert=require("node:assert/strict");
const cols=["version","mode","pair","request","slot","model","sha256","bytes","threads","inputs","generated","repeats","domain","range_uj","max_watts"];
for(let k=0;k<3;k++)cols.push("start"+k+"_ns","e"+k+"_uj","end"+k+"_ns","epoch"+k+"_ms","local"+k);
cols.push("prefill_uj","cached_uj","output_sha256","logical_cpu_ids");
function fixture(direct=true){
  const text=[cols.join(",")],first=[1,0,1,1,0,1,0,0,1,0,0,1];
  const z=Date.UTC(2035,0,22),cap=1e9;
  let current=995000000;
  for(let j=0;j<24;j++)for(let k=0;k<2;k++){
    const b=first[j>>1]^(j%2)^k,model=["signed","field"][b];
    const row=["field-1","panel","field",j,k,model,pgHashes[model],205805888,4,64,32,1,direct?"package-0":"absent",direct?cap:0,direct?100:0];
    const e=[0,b?15000000:20000000,b?30000000:40000000];
    for(let i=0;i<3;i++){
      const m=2000+3000*(2*j+k)+1000*i;
      const ns=10000000000000000n+BigInt(m)*1000000n;
      current=(current+e[i])%cap;
      row.push(String(ns),direct?current:-1,String(ns+500n),z+m,new Date(z+m).toISOString().slice(0,-1));
    }
    row.push(direct?e[1]:-1,direct?e[2]:-1,"f".repeat(64),direct?"0+2+4+6":"");text.push(row.join(","));
  }
  return text.join("\n");
}
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-8);
const test=fixture(),out=pgSummarize(pgPanel(test));
near(out.a.input,20);near(out.a.decode,40);near(out.a.allJ,60/32);
near(out.b.allJ,45/32);near(out.ratio.allJ,.75);near(out.ci.allJ[1],.75);
assert.throws(()=>pgPanel(test.replace(",15000000,30000000,",",15000000,1,")));
assert.throws(()=>pgPanel(test.replace("package-0","absent")));
assert.throws(()=>pgPanel(test.replace(",field,"+pgHashes.field,",signed,"+pgHashes.field)));
assert.throws(()=>pgPanel(test.slice(0,test.lastIndexOf("\n"))));
const absent=fixture(false);
const no=pgSummarize(pgPanel(absent));assert.ok(!("allJ" in no.a));
assert.throws(()=>pgPanel(absent.replace(",-1,",",0,")));
const sensor=["Date;Time;CPU Package Power [W]"];
for(let t=0;t<=147000;t+=100)sensor.push("22.01.2035;"+new Date(t).toISOString().slice(11,23)+";17,5");
const integral=pgSensor(sensor.join("\r\n"),"dmy");
const estimated=pgSummarize(pgPanel(absent,integral,100));
near(estimated.a.allJ,35/32);near(estimated.a.lower,17.5*1.8/32);
near(estimated.a.upper,17.5*2.2/32);near(estimated.ratio.allJ,1);
assert.throws(()=>pgSensor(sensor.slice(0,4).join("\n"),"mdy"));
assert.throws(()=>pgPanel(absent,pgSensor(sensor.slice(0,70).join("\n"),"dmy"),100));
assert.throws(()=>pgPanel(absent,pgSensor([sensor[0],...sensor.slice(1,70),...sensor.slice(81)].join("\n"),"dmy"),100));
assert.throws(()=>pgPanel(test,integral,100));
assert.equal(pgTime("01/22/2035","12:00:00 AM","mdy"),Date.UTC(2035,0,22));
console.log("Passed in-memory unit tests only. No physical measurement.");


// Two complete passes must agree on outputs, order and ordinary request count.
const one=absent.replaceAll(",panel,",",single,");
const long=absent.split("\n").slice(1).map(s=>{
  const v=s.split(",");v[1]="long";v[11]=8;
  for(let i=0;i<3;i++)for(const k of [15+5*i,17+5*i])v[k]=String(BigInt(v[k])+160000000000n);
  return v.join(",");
}).join("\n");
const full=one+"\n"+long;
const both=pgPanel(full,integral,100);
const stats=pgSummarize(both);near(stats.a.p95,1999.9995);near(stats.a.allJ,35/32/8);
near(stats.a.throughput,32/1.9999995);
assert.throws(()=>pgPanel(one));
assert.throws(()=>pgPanel(full.slice(0,full.lastIndexOf("\n"))));
assert.throws(()=>pgPanel(full.replace("f".repeat(64),"1".repeat(64))));
assert.throws(()=>pgPanel(full.replace("single","panel")));
assert.throws(()=>pgPanel(full.replace(",long,",",wrong,")));
assert.throws(()=>pgPanel(test.replace(pgHashes.field,pgHashes.signed)));
assert.throws(()=>pgPanel(absent,pgSensor(sensor.map((s,i)=>s+";"+(i===0?"Core Thermal Throttling":"Yes")).join("\n"),"dmy")));
console.log("Combined session, incomplete runs, mismatch and throttling checks passed.");
