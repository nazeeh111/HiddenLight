/* Optional native canvas check. Run after exporting the demo payload.
   npm install --no-save @napi-rs/canvas ; node scripts/plot_check.cjs work/embedded.json */
"use strict";
const {readFileSync,writeFileSync}=require("node:fs");
const vm=require("node:vm");
const path=require("node:path");
const assert=require("node:assert/strict");
const {createCanvas,GlobalFonts}=require("@napi-rs/canvas");
const web=path.join(__dirname,"../src/hiddenlight/web");
const data=JSON.parse(readFileSync(process.argv[2],"utf8"));
GlobalFonts.registerFromPath(path.join(web,"PublicSans-Regular.woff2"),"Public Sans");
const canvases={};
const scope=vm.createContext({window:{devicePixelRatio:1},document:{getElementById:id=>canvases[id]}});
vm.runInContext(readFileSync(path.join(web,"plots.js"),"utf8"),scope);
for(const width of [608,670,332]){
  const height=width===332?260:306;
  for (const [id,w,h] of [["map",width,height],["heat",width,Math.round(height*.52)],["trace",width,Math.round(height*.48)-42],["strip",width*2,65],["image",width,340]]){
    const c=createCanvas(w,h);
    Object.assign(c,{clientWidth:w,clientHeight:h});
    canvases[id]=c;
  }
  for(const [key,source] of Object.entries(data.runs)){
    const d=source.run;
    assert.equal(d.slots,Object.values(d.counts).reduce((a,b)=>a+b,0));
    for(const i of [0,24,48,62,108,124,138,150,185,d.slots-1]){
      for(const zone of [0,6,15]){
        scope.mapPlot(d,i,zone,true);
        const hint=scope.histogramPlots(d,d.frames[i],zone,"delta",null);
        assert.ok(hint.value.length>0);
        assert.ok(!hint.value.includes("NaN"));
        scope.stripPlot(d,i);
      }
    }
    scope.offlinePlot(source.offline);
    scope.mapPlot(d,150,6,true);
    scope.histogramPlots(d,d.frames[150],6,"delta",null);
    scope.stripPlot(d,150);
    const sheet=createCanvas(width*2+30,height+95),ctx=sheet.getContext("2d");
    ctx.fillStyle="#131315";ctx.fillRect(0,0,sheet.width,sheet.height);
    ctx.drawImage(canvases.map,0,0);
    ctx.drawImage(canvases.heat,width+30,0);
    ctx.drawImage(canvases.trace,width+30,height-canvases.trace.height);
    ctx.drawImage(canvases.strip,15,height+15);
    writeFileSync(path.join(path.dirname(process.argv[2]),key+"-plots-"+width+".png"),sheet.toBuffer("image/png"));
  }
  console.log(width, "px • all plot inputs checked");
}
