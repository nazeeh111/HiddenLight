"use strict";
const $=id=>document.getElementById(id);
const all=q=>[...document.querySelectorAll(q)];
const token=document.querySelector('meta[name="instrument"]').content;
const offlineData=$("embedded")?JSON.parse($("embedded").textContent):null;
const names={tracking:"Tracking",lost:"Lost track",absent:"Absent",insufficient:"Insufficient evidence",calibrating:"Calibrating",recorded:"Recorded estimate"};
const reasons={wall:"Wall reference",empty:"Empty reference",weak:"Weak return",unwitnessed:"No observed entry",column:"Localized return",quiet:"Quiet scene",diffuse:"Several plausible positions",gap:"Frame gap",movement:"Mount moved",recalibrate:"Calibration required",saturation:"Clipped return",supported:"Return supported",flat:"Flat histogram",timeout:"Timeout",corrupt:"Invalid frame"};
const sourceNames={simulation:"Simulation",device:"Device recording","serial-fixture":"Serial fixture","upstream-processed":"Published replay"};
const surfaceEvents=[[0,"Wall"],[24,"Empty reference"],[64,"Entry"],[100,"Stop"],[124,"Light change"],[176,"Exit"]];
const controlEvents=[[0,"Wall"],[24,"Empty reference"],[48,"Empty scene"],[124,"Light change"]];
const markers={
 "panel-211":surfaceEvents,"panel-212":surfaceEvents,
 "control-211":[...controlEvents,[171,"Default error"]],
 "control-212":[...controlEvents,[196,"Two-path error"]],
 stop:[[0,"Wall"],[24,"Empty reference"],[60,"Entry"],[94,"Stop"],[122,"Background step"],[212,"Exit"],[241,"Return"]],
 empty:[[0,"Wall"],[24,"Empty reference"],[48,"Empty scene"],[122,"Background step"],[185,"Second change"]],
 "post-exit":[[60,"Entry"],[94,"Stop"],[122,"Column change"],[212,"Exit"],[218,"False report"],[229,"Second error"],[241,"Return"]],
 "column-empty":[[48,"Empty scene"],[122,"Column change"],[218,"Matched slot"],[229,"Second check"]],
 faults:[[60,"Entry"],[108,"Dropped frames"],[137,"Saturation"],[180,"Mount shift"],[225,"New calibration"],[289,"Return"]],
 ambiguous:[[24,"Empty reference"],[60,"Static onset"],[122,"Background step"]]
};
let statusData,data,key="",index=0,zone=6,hover=null,signal="delta",view="replay",playing=false,serial=0,off=null;
let start,startingFrame,urls=[],other=null,intervalRevision=0;
let strict=null,matching=false;
const partners={stop:"empty",empty:"stop","post-exit":"column-empty","column-empty":"post-exit",
 "panel-211":"control-211","control-211":"panel-211","panel-212":"control-212","control-212":"panel-212"};
// Only bundled matched simulations can be overlaid. Decisions are already final.
function checkPair(a,b){
  if(a.source!=="simulation"||b.source!=="simulation"||a.profile!==b.profile||
    a.method!==b.method||a.policy.id!==b.policy.id||a.slots!==b.slots||
    a.frames.some((f,i)=>{
      const g=b.frames[i];
      return !g||f.t_ns!==g.t_ns||f.seq!==g.seq||f.phase!==g.phase||
        f.calibration!==g.calibration||!f.hist||!g.hist;
    }))throw new Error("Frame clocks, geometry, policy and reference fits must match.");
}
function pairControls(){
  const toggle=$("compare");
  toggle.hidden=view!=="replay"||!partners[key];
  toggle.disabled=matching||$("recording").disabled;
  $("rule").hidden=view!=="replay"||!data||data.clock==="index-only"||data.method!=="consensus";
  $("rule").disabled=toggle.disabled;
  $("rule").setAttribute("aria-pressed",String(!!strict));
  $("rule").textContent=strict?"Close rule comparison":"Compare rules";
  $("ruleDisplay").hidden=!strict;
  toggle.setAttribute("aria-pressed",String(!!other));
  toggle.textContent=other?"Close comparison":key.startsWith("control-")?"Compare panel":key==="column-empty"?"Compare exit":key==="empty"?"Compare stop and return":"Compare empty scene";
  $("match").hidden=!other;
  if(other){
    $("primaryName").textContent=statusData.names[key];
    $("matchedName").textContent=statusData.names[partners[key]];
  }
}
async function compare(){
  if(other){other=null;pairControls();render();return;}
  const partner=partners[key],rev=serial;
  if(!partner)return;
  matching=true;pairControls();$("compare").textContent="Matching frames…";
  try{
    const b=offlineData?offlineData.runs[partner].run:await request("/api/run?key="+partner);
    if(rev!==serial)return;
    checkPair(data,b);other=b;strict=null;
  }finally{if(rev===serial){matching=false;pairControls();render();}}
}
function summaryForRules(bundle){
  const n=bundle.withheld.length;
  const total=data.counts.tracking||0;
  const truth=data.simulated_reference;
  let summary=n+" of "+total+" reported positions withheld.";
  if(!truth)return summary+" No independent reference loaded.";
  let removed=0,lost=0;
  for(const i of bundle.withheld){
    const t=truth.slots[i],f=data.frames[i];
    if(!t)continue;
    if(!t[1])removed++;
    else if(Math.hypot(t[2]-f.x_m,t[3]-f.z_m)<=.15)lost++;
  }
  return summary+" Against the simulation, "+removed+" empty errors removed and "+lost+" hits within 15 cm lost.";
}
async function compareRules(){
  if(strict){strict=null;pairControls();render();return;}
  const rev=serial;
  matching=true;pairControls();$("rule").textContent="Replaying…";
  try{
    const row=offlineData?offlineData.runs[key].confirmation:
      await request("/api/confirmation?key="+encodeURIComponent(key),{});
    if(rev!==serial)return;
    if(row.method!=="predictive"||row.content_sha256!==data.content_sha256||
      row.base_policy!==data.policy.id||row.frames.length!==data.frames.length||
      row.frames.some((g,i)=>{
        const f=data.frames[i];
        return f.seq!==g.seq||g.t_ns!==f.t_ns||g.calibration!==f.calibration||
          (g.state==="tracking"&&f.state!=="tracking");
      }))throw new Error("Rule comparison requires the same samples and reference history.");
    $("ruleScore").textContent=summaryForRules(row);
    $("withheld").disabled=!row.withheld.length;
    strict=row;other=null;
  }finally{if(rev===serial){matching=false;pairControls();render();}}
}
function alertMessage(message=""){$("error").textContent=message;$("error").hidden=!message;}
async function request(url,body=null){
  const options=body===null?{}:{method:"POST",headers:{"X-HiddenLight":token},body:body instanceof File?body:JSON.stringify(body)};
  const response=await fetch(url,options);
  const item=await response.json();
  if(!response.ok)throw new Error(item.error||"Local request failed.");
  return item;
}
const guard=fn=>async(...args)=>{alertMessage();try{await fn(...args);}catch(error){alertMessage(error.message);}};
const make=(tag,text)=>{const el=document.createElement(tag);el.textContent=text;return el;};
let pairKey="repeat",visits=offlineData?.challenge;
async function loadVisits(){
  if(!visits)visits=await request("/api/challenge");
  showVisits();
}
function showVisits(){
  if(!visits||view!=="challenge")return;
  const paired=visits.cases[pairKey],d=paired.decision;
  visitPlot("initial",visits.first,visits.bins);visitPlot("follow",paired.image,visits.bins);
  all("[data-pair]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.pair===pairKey)));
  $("move").textContent=d.dx_m?(d.dx_m>0?"+":"")+(100*d.dx_m).toFixed(0)+" cm":"Same position";
  $("claim").textContent=({repeat:"Still ambiguous",target:"Room-fixed return",echo:"No supported target",twin:"Identical data, wrong identity"})[pairKey];
  $("interpret").textContent=({
    repeat:"New samples reduce random noise. Here the two hypotheses predict the same shape at the original position, so extra samples alone cannot distinguish them.",
    target:"The delay pattern shifts as predicted for a target in the room. The result rules against a sensor-fixed echo under the simulated model. It cannot identify the object.",
    echo:"The return stays tied to the sensor. The shifted observation fails the test for a room-fixed target. The tracker withholds a position.",
    twin:"This empty scene contains room-fixed clutter with exactly the target response. Both recordings match the target example byte for byte. A positive result is a false identification unless presence is measured independently."
  })[pairKey];
  const candidate=d.position_m?d.position_m.map(x=>x.toFixed(2)+" m").join(", "):"—";
  const rows=[["Visit A proposal",(paired.plan.offset_m>0?"+":"")+(100*paired.plan.offset_m).toFixed(0)+" cm"],
    ["Profile contrast",d.score.toFixed(2)],["Null rank p",d.p_value===null?"Not identifiable":d.p_value.toFixed(3)],
    ["Conditional candidate",candidate],["Each visit","12 wall · 12 empty · 8 scene"],["Decision level","1% per episode"]];
  $("challengeFacts").replaceChildren();
  for(const [name,v] of rows){const row=make("div","");row.append(make("dt",name),make("dd",v));$("challengeFacts").append(row);}
}

let evidence=offlineData?.studies,showCounts=false;
const digits=n=>n.toLocaleString("en-US");
const comparisonNames=["Motion + columns","Sequential confirmation"];
const sum=values=>values.reduce((s,x)=>s+x,0);
function showMinute(study){
  if(!$("room").children.length){
    study.pairs.forEach((v,i)=>$("room").add(new Option("Block "+v.block,String(i))));
    $("room").value="0";$("strength").value="hold-100";
  }
  const level=$("strength").value,goal=Number($("goal").value);
  const sec=Number($("second").value)-1,pair=study.pairs[Number($("room").value)];
  $("goalValue").textContent=goal+"%";
  $("restoreGoal").disabled=goal===90;
  $("secondValue").textContent=String(sec+1);
  $("minuteRows").replaceChildren();
  const joints=[],readings=[],totals=[];
  for(const [j,control] of study.controls.entries()){
    const n=study.pairs.map(v=>sum(v[level][j].hits));
    const joint=n.filter((k,i)=>k>=goal*15&&study.pairs[i].empty[j].total===0).length;
    const whole=n.filter(k=>k===1500).length;
    joints.push(joint);
    const tr=make("tr",""),head=make("th",comparisonNames[j]);
    head.setAttribute("scope","row");tr.append(head);
    for(const [k,total] of [[sum(n),45000],[whole,30],[joint,30],[control.affected,control.n]]){
      const label=digits(k)+" / "+digits(total);
      const el=make("td",showCounts?label:(100*k/total).toFixed(1)+"%");
      el.title=label;tr.append(el);
    }
    tr.append(make("td",(100*control.upper).toFixed(3)+"%"));
    $("minuteRows").append(tr);
    const v=pair[level][j];
    readings.push((j?"Sequential":"Motion")+" · "+v.hits[sec]+" hits, "+v.far[sec]+" far, "+pair.empty[j].seconds[sec]+" false");
    totals.push((j?"Sequential":"Motion")+" · "+digits(sum(v.hits))+" / 1,500 held, "+pair.empty[j].total+" false in the full control");
  }
  $("pairFinding").textContent="Both passed in "+joints[0]+" of 30 pairs with the motion rule and "+joints[1]+" with sequential confirmation.";
  $("secondCounts").textContent=readings.join("   /   ");
  $("pairExplanation").textContent=totals.join("   /   ");
  minutePlot(pair,level,sec);
}

function showOnset(item,queued){
  const offset=Number($("offset").value),slot=offset+8;
  const clock=queued?"queued":"timely";
  const selected=$("onsetMetric").value||"hits";
  const measure=selected==="timely"?clock:selected;
  const rows=$("onsetRows");
  rows.replaceChildren();
  $("offsetValue").textContent=(offset>0?"+":"")+offset+"  ·  "+(offset*40)+" ms";
  const first=item.aligned[0];
  $("onsetInfo").textContent=({
    hits:"Correct within 15 cm in "+first.present+" occupied takes. Withheld positions are misses.",
    timely:"Correct within 15 cm and 40 ms, "+(queued?"including the modeled wait.":"timing each update separately."),
    identified:"Correct column pair and delay within 1.5 bins. No credit for activation before or at the onset.",
    false:"Any position in the "+first.empty+" empty controls counts as an error. Shorter bars are better."
  })[selected];
  const [level,contrast]=item.aligned.slice(-2);
  $("onsetSummary").textContent="At frame +35, checked contrast identified the source in "+contrast.identified.at(-1)+
    " takes and checked level in "+level.identified.at(-1)+". Source identification and correct target localization can disagree.";
  item.aligned.forEach((v,i)=>{
    const tr=make("tr",""),head=make("th",item.rows[i].name);
    head.setAttribute("scope","row");tr.append(head);
    for(const key of ["hits",clock,"identified","false"]){
      const n=v[key]?.[slot],base=key==="false"?v.empty:v.present;
      const fraction=n==null?"—":digits(n)+" / "+digits(base);
      const entry=make("td",showCounts||n==null?fraction:(100*n/base).toFixed(1)+"%");
      entry.title=fraction;tr.append(entry);
    }
    rows.append(tr);
  });
  onsetPlot(item.aligned,measure,offset);
}

function showPairs(item,queued){
  const select=$("jointFilter");
  $("jointControl").hidden=!item.joint;
  if(select.dataset.study!==item.title){
    select.replaceChildren(new Option("Frames","frames"));
    item.joint?.forEach((v,j)=>select.add(new Option(v.title,String(j))));
    if(item.aligned)select.add(new Option("Change timeline","onset"));
    select.value="frames";
    select.dataset.study=item.title;
  }
  const choice=item.joint?.[select.value];
  $("jointView").hidden=!choice;
  const timeline=!!item.aligned&&select.value==="onset";
  $("onsetView").hidden=!timeline;
  if(timeline){
    $("studyTable").hidden=true;
    showOnset(item,queued);return true;
  }
  if(!choice)return false;
  $("studyTable").hidden=true;
  const body=$("jointRows");
  body.replaceChildren();
  $("jointNote").textContent=choice.blocks?
    "A block passes a check when all four comparisons pass. Each of two detectors has one control shared by two panel types. The levels 600 and 1200 describe incident brightness before gating.":
    item.joint.some(v=>v.blocks)?
      "A hold lasts 76 frames. Each detector uses one empty control for two panels. Choose All blocks to require all four comparisons in each geometry.":
      "Each setting pairs a 104-frame first hold with a matching empty take. The 23-frame return hold is a separate result. The five backgrounds share room draws.";
  choice.rows.forEach((row,i)=>{
    const tr=make("tr",""),name=make("th",item.rows[i].name);
    name.setAttribute("scope","row");tr.append(name);
    for(const key of ["held","clear_control","joint","unbroken",queued?"queued":"timely"]){
      const n=row[key],label=digits(n)+" / "+digits(row.n);
      const td=make("td",showCounts?label:(100*n/row.n).toFixed(1)+"%");
      td.title=label;tr.append(td);
    }
    body.append(tr);
  });
  return true;
}

function showStudy(){
  if(!evidence)return;
  const item=evidence.studies[Number($("study").value)];
  $("rates").setAttribute("aria-pressed",String(!showCounts));
  $("counts").setAttribute("aria-pressed",String(showCounts));
  $("studyScope").textContent=item.scope;
  $("minute").hidden=!item.pairs;
  $("studyTable").hidden=!!item.pairs;
  const available=!!item.rows?.every(row=>row.queue);
  const queued=available&&$("backlog").checked;
  $("queueLabel").hidden=!available;
  $("queueNote").hidden=!queued;
  $("queueNote").textContent=queued?"Queue model · Each worker finishes its previous frame before starting the next. Delays restart at zero for each take.":"";
  if(showPairs(item,queued))return;
  if(item.pairs){showMinute(item);return;}
  $("studyFinding").textContent=item.description;
  $("studyJump").hidden=Number($("study").value)!==0;
  const body=$("studyRows");
  body.replaceChildren();
  for(const source of item.rows){
    const m=queued?{...source,...source.queue}:source;
    const tr=make("tr",""),head=make("th",m.name);
    head.setAttribute("scope","row");tr.append(head);
    for(const [k,n] of [["hits","present"],["timely","present"],["retained","stationary"],["false","empty"]]){
      const fraction=digits(m[k])+" / "+digits(m[n]);
      const rate=m[k]/m[n];
      const td=make("td",showCounts?fraction:(100*rate).toFixed(k==="false"?2:1)+"%");
      td.title=fraction;
      if(k==="retained"){
        const bar=make("meter","");bar.min=0;bar.max=1;bar.value=rate;
        bar.setAttribute("aria-hidden","true");td.append(bar);
      }
      tr.append(td);
    }
    const status=make("td",m.failed.join(", ")||"Passed all three");
    status.dataset.ok=String(!m.failed.length);
    tr.append(make("td",m.p90_m===null?"No positions":(100*m.p90_m).toFixed(1)+" cm"),
      make("td",m.p95_ms.toFixed(1)+" ms"),status);
    body.append(tr);
  }
}
async function loadStudy(){
  if(!evidence)evidence=await request("/api/studies");
  if(evidence.source!=="simulation")throw new Error("Simulation report unavailable.");
  if(!$("study").children.length){
    evidence.studies.forEach((item,i)=>$("study").add(new Option(item.title,String(i))));
    $("study").value="0";
  }
  showStudy();
}
function setView(next){
  pause();view=next;alertMessage();
  all("[data-page]").forEach(p=>p.hidden=p.id!==view);
  all("[data-view]").forEach(b=>{
    if(b.dataset.view===view){b.setAttribute("aria-current","page");$("title").textContent=b.title;}
    else b.removeAttribute("aria-current");
  });
  const independent=view==="challenge"||view==="capture"||view==="studies";
  document.querySelector(".scope").hidden=independent;
  document.querySelector(".tools").hidden=independent;
  $("footMode").hidden=independent;
  pairControls();
  if(view==="challenge")guard(loadVisits)();
  if(view==="studies")guard(loadStudy)();
  document.title="HiddenLight · "+$("title").textContent;
  render();
}
function setNames(){
  $("recording").replaceChildren(...Object.entries(statusData.names).map(([k,v])=>new Option(v,k)));
  $("recording").value=key;
}
function displayNumber(id,val,unit=""){
  const node=$(id);
  node.textContent=val===null?"—":val.toFixed(unit?2:1);
  if(unit && val!==null)node.append(make("small"," "+unit));
}
const evidenceText={
  wall:"The direct return from the wall sets a delay origin for each zone. A position requires a complete wall and empty reference.",
  empty:"This reference estimates the background and its noise. The target must be removed independently of the tracker.",
  quiet:"Three or more quiet frames support absence at the current sensitivity. A weak or dark object could still be present.",
  supported:"The earlier trajectory showed coherent displacement. The current location also passes the support test after removing each sensor column in turn.",
  unwitnessed:"A return alone could come from an object or from a background change. The tracker has yet to establish coherent displacement.",
  column:"The proposed position depends too much on a group of zones. Removing one column brought the evidence below the required minimum.",
  diffuse:"The position distribution is too broad. The tracker requires its 90% mass radius to be at most 18 cm.",
  weak:"The current observation does not support a location. A position from a previous frame is never carried forward as a measurement.",
  gap:"There is no measurement in this slot. A gap cannot establish absence.",
  timeout:"The host received no complete response in time. Check the cable and sensor configuration.",
  corrupt:"A frame was incomplete or malformed. Damaged samples are excluded from localization.",
  flat:"The timing bins contain no variation. Check the sensor and exposure before continuing.",
  saturation:"The values reached the recording's clip limit. The affected frame cannot support a position.",
  movement:"The wall timing or range changed too far from the fit. Check the mount, then collect new wall and empty references.",
  recalibrate:"The previous fit is invalid. Additional scene frames cannot replace the required wall and empty references."
};
function positionCheck(f,v){
  if(!v||f.x_m===null)return {miss:false,text:"No position"};
  if(!v[1])return {miss:true,text:"False position"};
  const error=Math.hypot(v[2]-f.x_m,v[3]-f.z_m);
  return {miss:error>.15,text:(100*error).toFixed(1)+" cm error"};
}
function referenceLine(f){
  const v=data.simulated_reference?.slots[f.seq];
  $("program").hidden=!v;
  if(!v)return;
  const [event,present]=v;
  const label={stationary:"Stopped",entry:"Entering",leaving:"Leaving",return:"Returning",restop:"Stopped",static_onset:"Stationary"}[event]||"Present";
  const result=positionCheck(f,v);
  $("program").dataset.miss=String(result.miss);
  $("referenceState").textContent=(present?label:"Absent")+" · "+result.text;
}
function opticalLine(){
  const model=data.optical_readout;
  $("optical").hidden=!model||!!strict||!!other;
  if($("optical").hidden)return null;
  const enabled=$("opticalToggle").checked;
  for(const id of ["opticalKey","opticalState","nextError"])$(id).hidden=!enabled;
  if(!enabled)return null;
  const g=model.frames[index],v=data.simulated_reference.slots[index];
  const result=positionCheck(g,v);
  $("opticalState").textContent=names[g.state]+(g.x_m===null?"":" · "+result.text);
  $("opticalState").dataset.miss=String(result.miss);
  return model;
}
function nextOpticalError(){
  pause();
  for(let step=1;step<=data.frames.length;step++){
    const i=(step+index)%data.frames.length,v=data.simulated_reference.slots[i];
    if([data.frames[i],data.optical_readout.frames[i]].some(f=>positionCheck(f,v).miss)){
      seek(i);return;
    }
  }
}
function explain(f,indexed){
  const availability=f.phase==="track"?"Unavailable":"Reference only";
  $("decisionAt").textContent="Frame "+f.seq+" · "+names[f.state];
  $("evidenceValues").hidden=indexed;
  $("showFit").hidden=indexed;
  $("showTwin").hidden=indexed||f.phase!=="track";
  if(indexed){
    $("evidenceSummary").textContent="These are published particle estimates. Independent presence and position labels are unavailable.";
    $("caveat").textContent="The original observation clock and raw calibration history are missing.";
    return;
  }
  const interrupted=data.origin?.startsWith("Incomplete");
  $("evidenceSummary").textContent=interrupted&&f.phase!=="track"&&f.epoch===data.frames.at(-1).epoch?
    data.calibration_issue:evidenceText[f.reason]||f.action;
  $("caveat").textContent=f.phase!=="track"?"Each reference belongs to its own acquisition settings and wall geometry.":
    f.weight==null?"An unavailable score gives no evidence of an empty scene.":
    "The weight and spread describe the fitted model. Clutter that copies the target's full history can pass the same checks.";
  const q=f.weight;
  const weight=q==null?"":q>.999?">0.999":q<.001?"<0.001":q.toFixed(3);
  $("weightReadout").textContent=q==null?availability:weight+" · "+(q<data.policy.threshold?"below ":"")+"minimum "+data.policy.threshold.toFixed(2);
  $("columnReadout").textContent=f.column_support==null?"No proposal tested":
    f.column_support.toFixed(2)+" · "+(f.column_support<data.policy.support?"below ":"")+"minimum "+data.policy.support.toFixed(2);
  const invalid=f.reason==="movement"||f.reason==="recalibrate"||
    (f.phase!=="track"&&f.epoch===data.frames.at(-1).epoch&&!!data.calibration_issue);
  $("fitReadout").textContent=invalid?"Invalid · remeasure both references":
    f.calibration?"Epoch "+f.epoch+" · "+f.calibration:"Pending";
}
function render(){
  if(!data)return;
  if(view==="studies"&&evidence&&$("study").children.length){
    const item=evidence.studies[Number($("study").value)];
    if(item.pairs)showMinute(item);
    else if(item.aligned&&!$("onsetView").hidden)showOnset(item,$("backlog").checked);
    return;
  }
  if(view==="challenge"){showVisits();return;}
  if(view==="offline"){offlinePlot(off);return;}
  if(view!=="replay")return;
  const f=data.frames[index], indexed=data.clock==="index-only";
  explain(f,indexed);
  referenceLine(f);
  $("state").textContent=names[f.state];
  $("reason").textContent=reasons[f.reason]||"";
  $("action").textContent=f.action;
  displayNumber("x",f.x_m,"m");displayNumber("z",f.z_m,"m");
  displayNumber("radius",f.radius_m,"m");displayNumber("score",f.score);
  $("frame").value=index;$("seek").value=index;
  $("clock").textContent=indexed?"Index only":f.time_s.toFixed(2)+" s";
  $("cal-note").textContent=indexed?"Published plane":f.calibration?"Calibration "+f.epoch:"Reference pending";
  $("prev").disabled=index===0;$("next").disabled=index===data.frames.length-1;
  const hasRef=Boolean(data.backgrounds[f.calibration]);
  all("[data-signal]").forEach(button=>{
    button.disabled=button.dataset.signal==="delta"&&!hasRef;
    button.setAttribute("aria-pressed",String(button.dataset.signal===(hasRef?signal:"raw")));
    if(button.dataset.signal==="raw")button.textContent=indexed?"Processed":data.settings.unit==="CNH_x1000"?"Signed CNH":"Raw";
  });
  const model=opticalLine();
  mapPlot(data,index,zone,$("ray").checked,model);
  const values=histogramPlots(data,f,zone,signal,hover,other);
  if(other){
    const g=other.frames[index];
    const position=g.x_m===null?"":" · "+g.x_m.toFixed(2)+", "+g.z_m.toFixed(2)+" m";
    $("comparisonReadout").textContent="Lower strip · "+names[g.state]+position+" · "+values.compare;
  }
  $("bin").textContent=values.value;
  $("unit").textContent=values.caption;
  $("gate").textContent=f.hist?"Color max "+values.limit:"Gap";
  if(strict){
    const g=strict.frames[index];
    $("ruleState").textContent="Lower strip · "+names[g.state]+(g.reason==="prediction"?" · Withheld":"");
    $("support").textContent=(g.probe_support===null?"No prior probe":"Prior location support "+g.probe_support.toFixed(2))+
      " · Evidence "+g.accumulated.toFixed(2)+" / "+strict.policy.boundary.toFixed(2);
  }
  stripPlot(data,index,other||strict||model);
}
function seek(n){index=Math.max(0,Math.min(data.frames.length-1,Math.round(n)||0));render();}
function pause(){
  playing=false;
  $("play").setAttribute("aria-label","Play");$("play").lastElementChild.textContent="Play";
  $("play").querySelector("path").setAttribute("d","m7 4 13 8-13 8Z");
}
function tick(now){
  if(!playing)return;
  const elapsed=(now-start)/1000*Number($("rate").value);
  let n=startingFrame;
  if(data.clock==="index-only")n+=Math.floor(elapsed*14);
  else{
    const t=data.frames[n].time_s+elapsed;
    while(n+1<data.frames.length&&data.frames[n+1].time_s<=t)n++;
  }
  if(n!==index)seek(n);
  if(index===data.frames.length-1)pause();
  else requestAnimationFrame(tick);
}
function play(){
  if(!data)return;
  if(playing)return pause();
  if(index===data.frames.length-1)seek(0);
  playing=true;start=performance.now();startingFrame=index;
  $("play").setAttribute("aria-label","Pause");$("play").lastElementChild.textContent="Pause";
  $("play").querySelector("path").setAttribute("d","M6 5h4v14H6zm8 0h4v14h-4Z");
  requestAnimationFrame(tick);
}
function details(){
  const m=data.settings,g=data.geometry,published=data.clock==="index-only";
  const rows=[
    ["Source",sourceNames[data.source]],["Session",data.session],["Clock",data.clock],
    ["Histogram",m.zones+" zones × "+m.bins+" bins"],["Bin width",m.bin_ps*(m.subsample||1)+" ps"],
    ["Wall distance",g.wall_m.toFixed(3)+" m"],["Screen corner",g.screen_x+" m, "+g.screen_z+" m"],
    ["Method",data.method],["Min. column support",data.policy.support??"—"],["Evidence policy",data.policy.id||"Upstream estimates"],
    ["Wall slots",data.references.wall],["Empty slots",data.references.empty]
  ];
  if(!published)rows.push(["Sensor",m.sensor],["Firmware",m.firmware],
    ["Requested rate",m.hz+" Hz"],["Integration setting",m.integration_ms+" ms"],
    ["First bin","Wall "+m.wall_start+", scene "+m.start],["Acquisition profile",data.profile]);
  else rows.push(["Input digest",data.policy.inputs_sha256]);
  $("scopeNote").textContent=data.origin+(data.calibration_issue?" · "+data.calibration_issue:"")+(data.simulated_reference?" · "+data.simulated_reference.selection:"")+(published?" · Acquisition times and independent labels are unavailable. Replay uses 14 frames per second for display only.":"");
  $("facts").replaceChildren();
  for(const [label,value] of rows){const row=make("div","");row.append(make("dt",label),make("dd",value));$("facts").append(row);}
  $("history").replaceChildren();
  if(!data.history.length)$("history").append(make("p",published?"Calibration unavailable for these processed inputs.":"No completed calibration in this recording."));
  data.history.forEach((c,i)=>{
    const a=make("article","");
    a.append(make("h3","Fit "+(i+1)+" · "+c.id),make("p",c.wall_slots.length+" wall and "+c.empty_slots.length+" empty frames · "+c.seconds.toFixed(2)+" s sampled · "+c.elapsed_s.toFixed(2)+" s elapsed"),
      make("p","Survey RMS difference "+c.rms_mm.toFixed(1)+" mm · wall peaks "+Math.min(...c.wall_bins).toFixed(1)+" to "+Math.max(...c.wall_bins).toFixed(1)+" bins"));
    const b=make("button","View reference");b.className="outline";b.onclick=()=>{setView("replay");seek(c.empty_slots[0]);};
    a.append(b);$("history").append(a);
  });
}
function showOffline(result){
  off=result;offlinePlot(result);
  $("offResult").textContent=result?(result.estimate_m?
    "Candidate at X "+result.estimate_m[0].toFixed(2)+" m, Z "+result.estimate_m[1].toFixed(2)+" m":"No peak above the offline threshold")+
    " · score "+result.peak_score.toFixed(1)+" · "+result.used+" usable frames · "+result.skipped+" skipped":"Select a scene interval outside calibration.";
}
async function openRecording(next,swap=false){
  const revision=++serial;pause();alertMessage();
  const prior=data;const paired=swap&&other&&partners[key]===next;
  ++intervalRevision;
  matching=false;$("rule").disabled=true;$("compare").disabled=true;
  $("recording").disabled=true;$("play").disabled=true;$("export").disabled=true;
  $("meta").textContent="Reading frames…";
  try{
    const item=paired?other:offlineData?offlineData.runs[next].run:await request("/api/run?key="+encodeURIComponent(next));
    if(revision!==serial)return;
    data=item;key=next;other=paired?prior:null;strict=null;
    $("opticalToggle").checked=true;
  }finally{
    if(revision===serial){
      $("recording").disabled=false;$("play").disabled=!data;$("export").disabled=!data;
      $("recording").value=key;pairControls();
      $("meta").textContent=data?data.settings.zones+" zones · "+data.settings.bins+" bins · "+(data.clock==="index-only"?"Frame order only":data.settings.hz+" Hz requested"):"Recording unavailable";
    }
  }
  const last=data.frames.length-1;
  $("origin").textContent=sourceNames[data.source];$("origin").dataset.source=data.source;
  $("length").textContent="/ "+last;
  $("frame").max=$("seek").max=$("first").max=$("last").max=last;
  $("legend").replaceChildren();
  for(const state of ["calibrating","tracking","absent","lost","insufficient","recorded"]){
    if(!data.counts[state])continue;
    const el=make("span",""),swatch=make("i","");swatch.className=state;
    el.append(swatch,document.createTextNode(names[state]+" · "+data.counts[state]));$("legend").append(el);
  }
  $("events").replaceChildren();
  for(const [slot,label] of markers[key]||[[0,"First frame"],[Math.round(last/2),"Midpoint"],[last,"Last frame"]]){
    const b=make("button",label);b.onclick=()=>{pause();seek(slot);};$("events").append(b);
  }
  $("footMode").textContent=data.clock==="index-only"?"Recorded estimates · no independent truth · 14 fps display only":
    (offlineData?"Standalone replay":"Local workspace")+" · "+data.method+" · spread shows conditional model uncertainty";
  details();
  const offlineBlocked=data.clock==="index-only"||!data.history.length;
  const begin=data.frames.findIndex(f=>f.phase==="track");
  $("first").value=markers[key]?124:Math.max(0,begin);
  $("last").value=markers[key]?172:Math.min(last,Math.max(0,begin)+49);
  $("interval").hidden=offlineBlocked||!!offlineData;
  $("offlineHint").textContent=offlineBlocked?"A full raw recording with valid calibration is required.":offlineData?
    "Frames 124–172. Use the local server to change the interval.":"X runs across the wall. Z increases down the image. Both axes are in metres.";
  $("preset").hidden=!offlineData||offlineBlocked;
  $("presetMethod").value="column-min";
  showOffline(offlineData?.runs[key].offline||null);
  if(offlineBlocked)$("offResult").textContent="No calibrated interval available.";
  if(!paired){
    zone=6;$("zone").value=zone;hover=null;signal="delta";
    const focus={faults:138,"post-exit":218,"column-empty":218,"control-211":171,"control-212":196};
    index=markers[key]?(focus[key]??150):Math.max(0,Math.round(last/2));
  }
  render();
}
function mode(){
  const live=statusData.mode==="device",cfg=statusData.profile;
  $("mode").textContent=live?"Device capture":"Rehearse a capture";
  $("modeText").textContent=live?"Only the board selected when starting the server is enabled. Each step saves a new local snapshot.":"No device enabled. These steps use the saved simulation and never write to a sensor.";
  $("rig").textContent=live?"VL53L8CH · "+cfg.settings.hz+" Hz requested · "+cfg.geometry.wall_m+" m surveyed standoff":"For live capture, identify the board with hiddenlight devices and start hiddenlight serve --port DEVICE.";
  $("slots-label").hidden=!live;
  document.querySelector("[data-stage=track]").textContent=live?"Start capture":"Replay simulated capture";
  if(!live)document.querySelector("[data-stage=wall]").textContent="Inspect simulated wall";
  jobState(statusData.job);
}
function jobState(job){
  const live=statusData.mode==="device";
  all("[data-stage]").forEach(b=>{
    b.disabled=job.busy|| (live&&b.dataset.stage==="wall"&&job.stage==="wall")|| (b.dataset.stage==="empty"&&job.stage!=="wall") ||
      (b.dataset.stage==="track"&&job.stage!=="empty"&&!(live&&job.stage==="track"));
  });
  $("review").hidden=job.busy||!job.source||!["track","recalibrate"].includes(job.stage);
  $("job").textContent=job.error|| (job.busy?"Acquiring "+job.stage+" · "+job.done+" slots"+(job.last?" · "+names[job.last.state]:""):
    job.stage?job.stage[0].toUpperCase()+job.stage.slice(1)+" complete · "+job.done+" slots"+(live?" · "+job.name:" · simulation"):"Ready for the wall reference.");
}
async function captureStage(stage){
  const slots=stage==="track"?Number($("slots").value):50;
  jobState({stage,busy:true,done:0});
  try{
    if(offlineData){
      const source=offlineData.runs.stop.run;
      const frames=source.frames.filter(f=>f.phase===stage);
      if(!frames.length||frames.some(f=>!f.hist)||stage==="empty"&&!source.history.length)throw new Error("Reference unavailable.");
      statusData.job={stage,busy:false,done:frames.length,source:"stop"};
    }else{
      statusData=await request("/api/capture",{stage,slots});
      await watchStage();
    }
  }finally{jobState(statusData.job);}
}
async function watchStage(){
  while(statusData.job.busy){
    jobState(statusData.job);
    await new Promise(resolve=>setTimeout(resolve,400));
    statusData=await request("/api/status");
  }
  jobState(statusData.job);setNames();
}
function exportDialog(){
  for(const url of urls)URL.revokeObjectURL(url);
  urls=[];
  for(const ext of ["zip","csv","hlz"]){
    const a=$(ext);
    a.hidden=ext==="hlz"&&data.clock==="index-only";
    if(a.hidden)continue;
    a.download=key+"."+ext;
    if(offlineData){
      const bytes=Uint8Array.from(atob(offlineData.runs[key].downloads[ext]),c=>c.charCodeAt(0));
      a.href=URL.createObjectURL(new Blob([bytes]));urls.push(a.href);
    }else a.href="/api/export?key="+encodeURIComponent(key)+"&format="+ext;
  }
  $("zipNote").textContent=data.clock==="index-only"?"Processed histograms and recorded estimates only.":"The bundle includes histograms, settings, calibration history and frame decisions.";
  if(data.simulated_reference)$("zipNote").textContent+=" The programmed simulation labels are in a separate file.";
  if(data.optical_readout)$("zipNote").textContent+=" The archived two-path decisions are in optical-readout.json.";
  $("downloads").showModal();
}
async function init(){
  $("open").hidden=!!offlineData;
  for(let i=0;i<16;i++)$("zone").add(new Option("Zone "+i,i));
  statusData=offlineData?{mode:"rehearsal",names:offlineData.names,initial:"stop",job:{busy:false}}:await request("/api/status");
  setNames();mode();
  if(statusData.job.busy)guard(watchStage)();
  all("[data-pair]").forEach(b=>b.onclick=()=>{pairKey=b.dataset.pair;showVisits();});
  all("[data-view]").forEach(b=>b.onclick=()=>setView(b.dataset.view));
  all("[data-stage]").forEach(b=>b.onclick=guard(()=>captureStage(b.dataset.stage)));
  $("review").onclick=guard(async()=>{await openRecording(statusData.job.source);setView("replay");});
  $("study").onchange=$("backlog").onchange=$("jointFilter").onchange=showStudy;
  $("strength").onchange=$("room").onchange=showStudy;
  $("second").oninput=$("goal").oninput=showStudy;
  $("restoreGoal").onclick=()=>{$("goal").value="90";showStudy();};
  $("offset").oninput=$("onsetMetric").onchange=showStudy;
  $("onsetZero").onclick=()=>{$("offset").value="0";showStudy();};
  $("onsetPlot").onclick=e=>{
    const {left,step}=onsetScale($("onsetPlot").clientWidth);
    $("offset").value=String(Math.max(-8,Math.min(35,Math.floor((e.offsetX-left)/step)-8)));
    showStudy();
  };
  $("minutePlot").onclick=e=>{
    const w=$("minutePlot").clientWidth,left=w<560?76:135;
    $("second").value=String(Math.max(1,Math.min(60,1+Math.floor(60*(e.offsetX-left)/(w-left-14)))));
    showStudy();
  };
  $("rates").onclick=()=>{showCounts=false;showStudy();};
  $("counts").onclick=()=>{showCounts=true;showStudy();};
  $("studyJump").onclick=guard(async()=>{await openRecording("post-exit");setView("replay");seek(218);});
  $("showFit").onclick=()=>setView("details");
  $("showTwin").onclick=()=>{pairKey="twin";setView("challenge");};
  $("compare").onclick=guard(compare);
  $("rule").onclick=guard(compareRules);
  $("withheld").onclick=()=>{
    if(!strict?.withheld.length)return;
    pause();seek(strict.withheld.find(i=>i>index)??strict.withheld[0]);
  };
  $("swap").onclick=guard(()=>openRecording(partners[key],true));
  $("presetMethod").onchange=()=>{
    const sample=offlineData.runs[key];
    showOffline($("presetMethod").value==="projected"?sample.projected:sample.offline);
  };
  $("recording").onchange=guard(()=>openRecording($("recording").value));
  $("open").onclick=()=>$("input").click();
  $("input").onchange=guard(async()=>{
    const file=$("input").files[0];if(!file)return;
    $("input").value="";pause();
    const r=await request("/api/open",file);
    statusData=await request("/api/status");setNames();await openRecording(r.key);setView("replay");
  });
  $("export").onclick=exportDialog;$("close").onclick=()=>$("downloads").close();
  $("zone").onchange=()=>{zone=Number($("zone").value);render();};
  $("ray").onchange=render;
  $("opticalToggle").onchange=render;
  $("nextError").onclick=nextOpticalError;
  all("[data-signal]").forEach(b=>b.onclick=()=>{signal=b.dataset.signal;render();});
  $("play").onclick=play;
  $("prev").onclick=()=>{pause();seek(index-1);};$("next").onclick=()=>{pause();seek(index+1);};
  $("seek").oninput=()=>{pause();seek(Number($("seek").value));};
  $("frame").onchange=()=>{pause();seek(Number($("frame").value));};
  $("rate").onchange=()=>{if(playing){start=performance.now();startingFrame=index;}};
  $("heat").onclick=e=>{zone=Math.min(15,Math.max(0,Math.floor((e.offsetY-3)*16/($("heat").clientHeight-6))));$("zone").value=zone;render();};
  for(const id of ["trace","heat"]){
    $(id).onpointermove=e=>{
      if(!data)return;
      hover=Math.min(data.settings.bins-1,Math.max(0,Math.floor((e.offsetX-39)*data.settings.bins/($(id).clientWidth-44))));render();
    };
    $(id).onpointerleave=()=>{hover=null;render();};
  }
  $("interval").oninput=()=>{++intervalRevision;showOffline(null);};
  $("interval").onsubmit=guard(async e=>{
    e.preventDefault();const revision=++intervalRevision;
    $("rebuild").disabled=true;showOffline(null);$("offResult").textContent="Combining samples…";
    try{
      const result=await request("/api/offline?key="+encodeURIComponent(key),{first:Number($("first").value),last:Number($("last").value),estimator:$("estimator").value});
      if(revision===intervalRevision)showOffline(result);
    }catch(error){if(revision===intervalRevision){showOffline(null);throw error;}}
    finally{$("rebuild").disabled=false;}
  });
  document.addEventListener("keydown",e=>{
    if(!data||view!=="replay"||$("downloads").open||e.target.matches("button,input,select,a"))return;
    if(e.key===" "){e.preventDefault();play();}
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();pause();seek(index+(e.key==="ArrowLeft"?-1:1));}
  });
  window.addEventListener("resize",render);
  await openRecording(statusData.initial);await document.fonts.ready;render();
}
guard(init)();
