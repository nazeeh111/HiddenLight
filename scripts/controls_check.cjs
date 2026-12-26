/* Exercise the actual standalone controllers against small DOM test doubles and a
   native canvas. This checks data and events. It cannot check a browser's layout.
   After hiddenlight standalone work/HiddenLight.html, install @napi-rs/canvas
   locally and run node scripts/controls_check.cjs work/HiddenLight.html */
"use strict";
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");
const { createCanvas } = require("@napi-rs/canvas");
const source = readFileSync(process.argv[2],"utf8");
const scripts = [...source.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const data = scripts.find(m=>m[1].includes('id="embedded"'))[2];
const code = scripts.filter(m=>!m[1]).map(m=>m[2]);
assert.equal(code.length,2);
assert(!source.includes('src="app.js"')&&!source.includes("LOCAL_TOKEN"));

class Control {
  constructor(){
    this.attrs = {};
    this.dataset = {};
    this.children = [];
    this.hidden = this.disabled = false;
  }
  setAttribute(k,v){ this.attrs[k]=v; }
  removeAttribute(k){ delete this.attrs[k]; }
  append(...nodes){ this.children.push(...nodes); }
  replaceChildren(...nodes){ this.children=nodes; }
  add(node){ this.append(node); }
  showModal(){ this.open=true; }
  close(){ this.open=false; }
  matches(){ return false; }
  querySelector(q){ assert.equal(q,"path");return new Control(); }
}
const ids={}, indexed=[], classes={};
const sizes = {onsetPlot:[734,276],minutePlot:[965,230],map:[608,306],heat:[608,159],trace:[608,105],strip:[1216,65],
  image:[511,340],initial:[608,216],follow:[608,216]};
for(const [,tag,attrs] of source.matchAll(/<(button|input|div|canvas|nav|a|select|p|article|section|dialog|dl|span|label|h1|h2|h3|b|strong|dd|form|tbody)\b([^>]*)>/g)){
  const attr=k=>attrs.match(new RegExp('\\b'+k+'="([^"]+)"'))?.[1];
  const id=attr("id"), el=new Control();
  el.id=id;
  el.title=attr("title");
  el.disabled=/\bdisabled\b/.test(attrs);
  el.hidden=/\bhidden\b/.test(attrs);
  el.value=attr("value")||"";
  for(const [,k,v] of attrs.matchAll(/data-(\w+)(?:="([^"]+)")?/g))el.dataset[k]=v||"";
  if(Object.keys(el.dataset).length)indexed.push(el);
  if(attr("class"))classes[attr("class")]=el;
  if(!id)continue;
  assert(!ids[id],"duplicate "+id);
  if(tag==="canvas"){
    const [w,h]=sizes[id];
    ids[id]=Object.assign(createCanvas(w,h),{clientWidth:w,clientHeight:h});
  }else ids[id]=el;
}
ids.embedded={textContent:data};
ids.play.lastElementChild=new Control();
ids.ray.checked=true;
ids.rate.value="1";
const $=id=>{ assert(id in ids,"unknown element "+id); return ids[id]; };
function all(q){
  const [,k,v]=q.match(/^\[data-(\w+)(?:=(\w+))?\]$/);
  return indexed.filter(el=>k in el.dataset && (!v||el.dataset[k]===v));
}
const one=q=>q.startsWith(".")?classes[q.slice(1)]:q.startsWith("meta")?{content:"standalone"}:all(q)[0];
const events={},blobs=new Map();
let raf;
const document={getElementById:$,querySelector:one,querySelectorAll:all,
  createElement:()=>new Control(),createTextNode:s=>s,fonts:{ready:Promise.resolve()},
  addEventListener:(k,f)=>events[k]=f};
const context=vm.createContext({
  document, window:{devicePixelRatio:1,addEventListener:(k,f)=>events[k]=f},
  performance:{now:()=>0}, requestAnimationFrame:f=>{raf=f;},
  Option:class {constructor(text,value){this.text=text;this.value=value;}},
  atob, Blob, URL:{createObjectURL:b=>{const u="blob:"+blobs.size;blobs.set(u,b);return u;},revokeObjectURL:u=>blobs.delete(u)},
  fetch:()=>{throw Error("unexpected network access");}
});
for(const text of code)vm.runInContext(text,context);
const clean=()=>assert.equal(ids.error.textContent,"",ids.error.textContent);
async function run(){
  await new Promise(resolve=>setImmediate(resolve));
  clean();
  assert.equal(ids.recording.value,"stop");
  assert.equal(ids.state.textContent,"Tracking");
  assert.equal(ids.frame.value,150);
  assert.match(ids.weightReadout.textContent,/minimum 0.50/);
  assert.match(ids.columnReadout.textContent,/6.94.*minimum 2.00/);
  assert.match(ids.evidenceSummary.textContent,/coherent displacement/);
  ids.showFit.onclick();assert.equal(ids.title.textContent,"Acquisition details");
  one("[data-view=replay]").onclick();
  ids.showTwin.onclick();assert.match(ids.claim.textContent,/wrong identity/);
  one("[data-view=replay]").onclick();
  ids.zone.value=11;ids.zone.onchange();
  ids.frame.value=123;ids.frame.onchange();
  await ids.compare.onclick();
  clean();
  assert(!ids.match.hidden);
  assert.match(ids.comparisonReadout.textContent,/Lower strip.*Bin/);
  await ids.swap.onclick();
  clean();
  assert.equal(ids.recording.value,"empty");
  assert.equal(ids.frame.value,123);assert.equal(ids.zone.value,11);
  assert.equal(ids.x.textContent,"—");
  assert.equal(ids.z.textContent,"—");
  assert.match(ids.comparisonReadout.textContent,/Tracking/);
  ids.heat.onpointermove({offsetX:40});assert.match(ids.bin.textContent,/Bin 0 /);
  assert.match(ids.comparisonReadout.textContent,/Bin 0 /);
  ids.heat.onpointerleave();
  await ids.compare.onclick();
  assert.equal(ids.match.hidden,true);
  ids.play.onclick();raf(400);
  assert.equal(ids.frame.value,133);
  ids.next.onclick();assert.equal(ids.frame.value,134);
  ids.prev.onclick();assert.equal(ids.frame.value,133);
  ids.recording.value="post-exit";await ids.recording.onchange();clean();
  assert.equal(ids.frame.value,218);assert.equal(ids.state.textContent,"Tracking");
  assert.equal(ids.referenceState.textContent,"Absent · False position");
  await ids.rule.onclick();clean();
  assert.equal(ids.ruleDisplay.hidden,false);
  assert.match(ids.ruleState.textContent,/Withheld/);
  assert.match(ids.ruleScore.textContent,/empty errors removed/);
  assert.match(ids.support.textContent,/Evidence.*13\.82/);
  ids.withheld.onclick();assert.equal(ids.frame.value,229);
  assert.match(ids.ruleState.textContent,/Withheld/);
  ids.frame.value=218;ids.frame.onchange();
  await ids.rule.onclick();assert(ids.ruleDisplay.hidden);
  await ids.rule.onclick();clean();
  await ids.compare.onclick();await ids.swap.onclick();clean();
  assert(ids.ruleDisplay.hidden);
  assert.equal(ids.frame.value,218);assert.equal(ids.recording.value,"column-empty");
  assert.equal(ids.referenceState.textContent,"Absent · No position");
  const optical=["panel-211","control-211","panel-212","control-212"];
  for(const key of ["stop","empty","post-exit","column-empty","ambiguous","faults",...optical]){
    ids.recording.value=key;await ids.recording.onchange();clean();
    assert.equal(ids.recording.value,key);
    assert.equal(ids.compare.hidden,!["stop","empty","post-exit","column-empty",...optical].includes(key));
    assert.equal(ids.optical.hidden,!optical.includes(key));
    if(optical.includes(key)){
      assert(ids.opticalToggle.checked);
      if(key==="panel-211"){
        assert.equal(ids.program.dataset.miss,"true");
        assert.equal(ids.opticalState.dataset.miss,"false");
      }
      if(key==="control-211")assert.match(ids.referenceState.textContent,/False position/);
      if(key==="control-212"){
        assert.equal(ids.frame.value,196);
        assert.match(ids.opticalState.textContent,/False position/);
        assert.equal(ids.opticalState.dataset.miss,"true");
      }
      ids.opticalToggle.checked=false;ids.opticalToggle.onchange();
      assert(ids.opticalState.hidden&&ids.nextError.hidden);
      ids.opticalToggle.checked=true;ids.opticalToggle.onchange();
      ids.nextError.onclick();
      assert(ids.opticalState.dataset.miss==="true"||ids.program.dataset.miss==="true");
      if(key==="control-212")assert.equal(ids.frame.value,197);
      const current=ids.frame.value;
      await ids.compare.onclick();clean();assert(ids.optical.hidden&&!ids.match.hidden);
      await ids.swap.onclick();clean();assert.equal(ids.frame.value,current);
      await ids.swap.onclick();clean();assert.equal(ids.recording.value,key);
      await ids.compare.onclick();clean();assert(!ids.optical.hidden&&ids.match.hidden);
    }
    await ids.rule.onclick();clean();
    assert(!ids.ruleDisplay.hidden);
    assert(ids.optical.hidden);
    if(key==="empty")assert(ids.withheld.disabled);
    for(const b of ids.events.children)b.onclick();
    await ids.rule.onclick();clean();
    if(key==="faults"){
      ids.frame.value=108;ids.frame.onchange();assert.equal(ids.bin.textContent,"Missing frame");assert.match(ids.evidenceSummary.textContent,/cannot establish absence/);
      ids.frame.value=137;ids.frame.onchange();assert.equal(ids.reason.textContent,"Clipped return");
      ids.frame.value=181;ids.frame.onchange();assert.match(ids.fitReadout.textContent,/Invalid/);
      ids.frame.value=274;ids.frame.onchange();assert.match(ids.fitReadout.textContent,/Epoch 2/);
      assert.equal(ids.history.children.length,2);
    }
    ids.export.onclick();assert(ids.downloads.open);assert.equal(blobs.size,3);
    assert.equal(ids.zipNote.textContent.includes("optical-readout.json"),optical.includes(key));
    for(const suffix of ["csv","hlz","zip"]){
      assert.equal(ids[suffix].download,key+"."+suffix);
      assert(blobs.get(ids[suffix].href).size>2000);
    }
    ids.close.onclick();
    one("[data-view=offline]").onclick();
    for (const method of ["projected","column-min"]){
      ids.presetMethod.value=method;ids.presetMethod.onchange();
      assert.match(ids.offResult.textContent,/usable frames/);
    }
    one("[data-view=details]").onclick();
    assert(ids.facts.children.length>10);
    one("[data-view=replay]").onclick();clean();
  }
  one("[data-view=challenge]").onclick();
  const claims=new Set();
  for(const c of all("[data-pair]")){c.onclick();claims.add(ids.claim.textContent);}
  assert.equal(claims.size,4);assert.equal(ids.challengeFacts.children.length,6);
  one("[data-view=studies]").onclick();clean();
  assert.equal(ids.study.children.length,9);
  assert.equal(ids.studyRows.children.length,14);
  assert(ids.queueLabel.hidden&&ids.queueNote.hidden);
  ids.counts.onclick();assert.equal(ids.studyRows.children[0].children[3].textContent,"4,144 / 4,160");
  ids.study.value="1";ids.study.onchange();
  assert.equal(ids.studyRows.children[1].children[4].textContent,"0 / 38,664");
  ids.rates.onclick();assert.equal(ids.studyRows.children[0].children[4].textContent,"1.56%");
  ids.study.value="2";ids.study.onchange();
  assert.equal(ids.studyRows.children[1].children[7].textContent,"Passed all three");
  assert(!ids.queueLabel.hidden);
  ids.backlog.checked=true;ids.backlog.onchange();ids.counts.onclick();
  assert(!ids.queueNote.hidden);
  assert.equal(ids.studyRows.children[0].children[2].textContent,"5,824 / 8,040");
  assert.equal(ids.studyRows.children[1].children[7].textContent,"latency");
  ids.study.value="4";ids.study.onchange();
  assert.equal(ids.studyRows.children[3].children[2].textContent,"3,555 / 10,752");
  ids.backlog.checked=false;ids.backlog.onchange();
  assert.equal(ids.studyRows.children[3].children[2].textContent,"7,857 / 10,752");
  assert(ids.studyJump.hidden);
  ids.study.value="6";ids.study.onchange();ids.counts.onclick();
  assert.equal(ids.studyRows.children[0].children[4].textContent,"4,757 / 7,424");
  assert.equal(ids.studyRows.children[1].children[4].textContent,"3 / 7,424");
  ids.study.value="8";ids.study.onchange();
  assert.equal(ids.studyRows.children.length,5);assert(!ids.queueLabel.hidden);
  assert.match(ids.studyRows.children[4].children[2].textContent,/17,920/);
  assert.match(ids.studyFinding.textContent,/2,880/);
  ids.backlog.checked=true;ids.backlog.onchange();
  assert.match(ids.studyRows.children[4].children[2].textContent,/17,920/);
  ids.backlog.checked=false;ids.backlog.onchange();
  const jCount=(r,c)=>ids.jointRows.children[r].children[c].textContent;
  assert(!ids.jointControl.hidden&&ids.jointView.hidden);
  ids.jointFilter.value="5";ids.jointFilter.onchange();
  assert(!ids.jointView.hidden&&ids.studyTable.hidden);
  assert.match(ids.jointNote.textContent,/four/);
  assert.match(jCount(0,3),/ \/ 40$/);
  ids.jointFilter.value="onset";ids.jointFilter.onchange();
  const selected=(r,c)=>ids.onsetRows.children[r].children[c].textContent;
  assert(!ids.onsetView.hidden&&ids.jointView.hidden&&ids.studyTable.hidden);
  ids.onsetZero.onclick();
  assert.equal(selected(4,1),"74 / 80");
  assert.equal(selected(4,3),"0 / 80");
  assert.equal(selected(0,3),"—");
  ids.offset.value="-8";ids.offset.oninput();
  assert.equal(selected(4,3),"—");
  ids.onsetPlot.onclick({offsetX:730});
  assert.equal(ids.offset.value,"35");
  assert.equal(selected(4,3),"74 / 80");
  assert.equal(selected(3,3),"55 / 80");
  assert.equal(selected(4,2),"62 / 80");
  assert.equal(selected(0,4),"25 / 40");
  for(const key of ["hits","identified","false","timely"]){
    ids.onsetMetric.value=key;ids.onsetMetric.onchange();
  }
  ids.backlog.checked=true;ids.backlog.onchange();
  assert.equal(selected(4,2),"50 / 80");
  assert.equal(selected(4,3),"74 / 80");
  ids.backlog.checked=false;ids.backlog.onchange();
  ids.rates.onclick();assert.equal(selected(3,3),"68.8%");
  ids.counts.onclick();
  ids.jointFilter.value="13";ids.jointFilter.onchange();
  assert(ids.onsetView.hidden);
  assert.match(jCount(0,3),/ \/ 5$/);
  ids.study.value="2";ids.study.onchange();
  assert(ids.jointView.hidden&&!ids.studyTable.hidden);
  ids.jointFilter.value="0";ids.jointFilter.onchange();
  assert.equal(jCount(0,1),"39 / 40");
  assert.equal(jCount(0,3),"32 / 40");
  assert.equal(jCount(1,3),"3 / 40");
  assert.equal(jCount(0,5),"28 / 40");
  ids.backlog.checked=true;ids.backlog.onchange();
  assert.equal(jCount(0,5),"11 / 40");
  ids.jointFilter.value="5";ids.jointFilter.onchange();
  assert.equal(jCount(0,3),"1 / 8");
  ids.rates.onclick();assert.equal(jCount(0,3),"12.5%");
  ids.counts.onclick();
  ids.study.value="4";ids.study.onchange();
  assert(ids.jointControl.hidden&&ids.jointView.hidden&&!ids.studyTable.hidden);
  ids.backlog.checked=false;ids.backlog.onchange();
  for(let i=0;i<ids.study.children.length;i++){
    ids.study.value=String(i);ids.study.onchange();
    if(!ids.minute.hidden){
      assert(ids.studyTable.hidden);
      const field=(i,n)=>ids.minuteRows.children[i].children[n].textContent;
      assert.equal(field(0,4),"283 / 300");assert.equal(field(1,4),"0 / 300");
      assert.equal(field(1,3),"18 / 30");assert.equal(field(1,2),"2 / 30");
      assert.equal(field(1,5),"0.994%");
      ids.goal.value="100";ids.goal.oninput();assert.equal(field(1,3),"2 / 30");
      ids.strength.value="hold-65";ids.strength.onchange();assert.equal(field(1,3),"0 / 30");
      ids.restoreGoal.onclick();assert.equal(field(1,3),"3 / 30");
      ids.room.value="29";ids.room.onchange();
      ids.minutePlot.onclick({offsetX:954});assert.equal(ids.secondValue.textContent,"60");
      assert.match(ids.secondCounts.textContent,/Sequential.*false/);
      assert.equal(ids.room.children.length,30);
      ids.rates.onclick();assert.equal(field(1,3),"10.0%");
      events.resize();clean();continue;
    }
    assert(!ids.studyTable.hidden);assert(ids.studyRows.children.length>=2);
  }
  ids.study.value="0";ids.study.onchange();assert(!ids.studyJump.hidden);
  await ids.studyJump.onclick();clean();
  assert.equal(ids.recording.value,"post-exit");assert.equal(ids.frame.value,218);
  one("[data-view=capture]").onclick();
  for(const c of all("[data-stage]")){assert(!c.disabled);await c.onclick();clean();}
  assert(!ids.review.hidden);await ids.review.onclick();clean();
  assert.equal(ids.recording.value,"stop");
  assert.equal(ids.title.textContent,"Replay");
  console.log("Standalone controllers, matched swaps, cursor, playback, exports, faults, interval methods, four second views and capture rehearsal passed.");
}
run().catch(error=>{console.error(error);process.exitCode=1;});
