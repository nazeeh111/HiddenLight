/* Data figure from the standalone example. Requires @napi-rs/canvas.
   node scripts/overview.cjs work/HiddenLight.html work/overview.png */
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {createCanvas,GlobalFonts} = require("@napi-rs/canvas");
const web=path.join(__dirname,"../src/hiddenlight/web");
for(const font of ["Regular","SemiBold","Bold"])
  GlobalFonts.registerFromPath(path.join(web,"PublicSans-"+font+".woff2"),"Public Sans");
const html=fs.readFileSync(process.argv[2],"utf8");
const data=JSON.parse(html.match(/id="embedded">([\s\S]+?)<\/script>/)[1]);
const a=data.runs.stop.run,b=data.runs.empty.run;
const index=150,zone=6,bin=39;
const f=a.frames[index],g=b.frames[index];
if(f.state!=="tracking"||g.x_m!==null||f.t_ns!==g.t_ns||f.calibration!==g.calibration)
  throw Error("expected the released paired examples");
const ratio=1.5;
const panels={};
for(const [id,w,h] of [["map",478,350],["heat",650,182],["trace",650,121],["strip",1068,66]]){
  panels[id]=Object.assign(createCanvas(w*ratio,h*ratio),{clientWidth:w,clientHeight:h});
}
const scope=vm.createContext({window:{devicePixelRatio:ratio},document:{getElementById:id=>panels[id]}});
vm.runInContext(fs.readFileSync(path.join(web,"plots.js"),"utf8"),scope);
scope.mapPlot(a,index,zone,true);
scope.histogramPlots(a,f,zone,"delta",bin,b);
scope.stripPlot(a,index,b);
const width=1240,height=630,sheet=createCanvas(width*ratio,height*ratio),c=sheet.getContext("2d");
c.scale(ratio,ratio);
const fg="#f3f4f7",soft="#b1b6c0",blue="#8abfff",gold="#efc271",line="#35373c";
function rect(x,y,w,h,fill){c.fillStyle=fill;c.fillRect(x,y,w,h);}
function caption(label,x,y,size=15,col=soft,weight=400,align="left"){
  c.fillStyle=col;c.font=weight+' '+size+'px "Public Sans",sans-serif';
  c.textAlign=align;c.fillText(label,x,y);
}
function draw(id,x,y){
  const p=panels[id]; c.drawImage(p,x,y,p.clientWidth,p.clientHeight);
}
rect(0,0,width,height,"#131315");
caption("Stationary object",34,47,27,fg,600);
caption("Simulation    /    Frame "+index+"    /    "+f.time_s.toFixed(2)+" s",width-34,45,16,soft,400,"right");
rect(34,68,width-68,1,line);rect(531,90,1,372,line);
caption("Relay geometry",34,103,17,fg,600);
caption("X "+f.x_m.toFixed(2)+" m    Z "+f.z_m.toFixed(2)+" m",506,103,15,blue,600,"right");
caption("Residuals by zone",556,103,17,fg,600);
caption("16 zones   ×   48 bins",1206,103,14,soft,400,"right");
draw("map",30,123);draw("heat",556,122);
caption("Zone "+zone+"    /    Simulated counts",556,333,14);
caption("Object",1092,333,14,blue,600,"right");
for(let j=0;j<3;j++)rect(1114+j*7,327,4,1.5,gold);
caption("Empty",1140,333,14,gold,600);
draw("trace",556,345);
rect(34,486,width-68,1,line);
caption("Decisions",34,518,16,fg,600);
let x=660;
for(const [name,color] of [["Reference","#92939a"],["Tracking","#599ce4"],["Absent","#53545a"],["Lost","#e27682"],["Insufficient","#b38e4e"]]){
  rect(x,508,16,6,color);caption(name,x+24,517,14);
  x+=c.measureText(name).width+44;
}
caption("Object",34,551,14,blue,600);
caption("Empty",34,570,14,gold,600);
draw("strip",133,530);
fs.writeFileSync(process.argv[3],sheet.toBuffer("image/png"));
