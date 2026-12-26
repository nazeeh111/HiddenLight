"use strict";
// The same cursor locates one decision, one histogram and the corresponding light path.
const Palette = {tracking:"#599ce4",absent:"#53545a",lost:"#e27682",insufficient:"#b38e4e",calibrating:"#92939a",recorded:"#599ce4"};
const muted="#adb1bb",ink="#efeff2",grid="#2b2b30",blue="#82bcff";
function panel(id) {
  const c=document.getElementById(id), w=c.clientWidth, h=c.clientHeight;
  const scale=window.devicePixelRatio || 1;
  if(c.width!==Math.round(w*scale)||c.height!==Math.round(h*scale)){
    c.width=Math.round(w*scale);c.height=Math.round(h*scale);
  }
  const g=c.getContext("2d");
  g.setTransform(scale,0,0,scale,0,0);g.clearRect(0,0,w,h);
  g.font='12px "Public Sans", system-ui,sans-serif';g.textBaseline="middle";
  function line(x,y,x2,y2,color=grid,width=1){
    g.lineWidth=width;g.strokeStyle=color;g.beginPath();g.moveTo(x,y);g.lineTo(x2,y2);g.stroke();
  }
  function label(value,x,y,color=muted,align="left"){
    g.textAlign=align;g.fillStyle=color;g.fillText(value,x,y);
  }
  function dot(x,y,r,color){g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle=color;g.fill();}
  function rect(x,y,a,b,color){g.fillStyle=color;g.fillRect(x,y,a,b);}
  return {g,w,h,line,label,dot,rect};
}
function mapPlot(data,index,zone,ray,model=null) {
  const {g,w,h,line,label,dot,rect}=panel("map"), f=data.frames[index];
  const geom=data.geometry, hist=data.history.find(c=>c.id===f.calibration);
  const published=data.clock==="index-only";
  const endZ=published?1.65:Math.max(geom.z_max+.12,geom.wall_m+.25);
  const minX=published?-1.9:Math.min(-.40,-geom.wall_m*.5);
  const maxX=published?.36:geom.x_max+.20;
  const scale=Math.min((w-42)/(maxX-minX),(h-52)/endZ);
  const z0=24, origin=30+(w-34-(maxX-minX)*scale)/2-minX*scale;
  const X=x=>origin+scale*x,Y=z=>z0+scale*z;
  const left=X(minX),right=X(maxX),bottom=Y(endZ);
  if(!published) {
    rect(X(geom.x_min),Y(geom.z_min),scale*(geom.x_max-geom.x_min),scale*(geom.z_max-geom.z_min),"#192027");
  }
  for(let i=Math.ceil(minX/.25);i*.25<=maxX;i++){
    const x=i*.25;
    line(X(x),z0,X(x),bottom);
    if(i%2===0) label(x.toFixed(1),X(x),bottom+15,muted,"center");
  }
  for(let z=0;z<=endZ;z+=.25){
    line(left,Y(z),right,Y(z));
    if(Math.round(z*4)%2===0)label(z.toFixed(1),left-8,Y(z),muted,"right");
  }
  label("X",right+4,bottom+15,ink,"right");
  label("Z",Math.max(6,left-16),bottom,ink,"center");
  line(left,z0,right,z0,"#9a9da6",3);
  label("Relay wall",left,9,ink);
  const sx=X(0),sy=Y(geom.wall_m), barrier=X(geom.screen_x),top=Y(geom.screen_z);
  const sample=hist?.spots_m || f.spots_m;
  const xs=sample?sample.map(p=>p[0]):[-.32*geom.wall_m,.32*geom.wall_m];
  const a=X(Math.min(...xs)),b=X(Math.max(...xs));
  g.fillStyle="#1d242b";g.beginPath();g.moveTo(a,z0+2);g.lineTo(sx,sy);g.lineTo(b,z0+2);g.fill();
  line(a,z0,sx,sy,"#526273");line(b,z0,sx,sy,"#526273");
  xs.forEach(x=>dot(X(x),z0,2.5,"#b3b8bf"));
  const selected=sample?.[zone];
  line(barrier,top,barrier,bottom,"#bec1c8",5);
  for(let y=top+6;y<bottom;y+=7)line(barrier-3,y,barrier+3,y-4,"#4d5057");
  label("Screen",barrier,top-13,ink,"center");
  if(f.x_m!==null) {
    if(ray && selected){
      const k=X(selected[0]),p=X(f.x_m),q=Y(f.z_m);
      const cross=(geom.screen_x-selected[0])/(f.x_m-selected[0]);
      const blocked=cross>0 && cross<1 && cross*f.z_m>=geom.screen_z;
      line(sx,sy,k,z0,blue,1.5);dot(k,z0,4,blue);
      if(!blocked)line(k,z0,p,q,blue,1.5);
      else {
        line(k,z0,barrier,Y(cross*f.z_m),"#deb465",1.5);
        label("Blocked path",right,9,"#deb465","right");
      }
    }
    // Never bridge a gap in the supported track.
    for(let j=index-1;j>=Math.max(index-90,0);j--){
      const p=data.frames[j],q=data.frames[j+1];
      if(p.x_m===null)break;
      g.globalAlpha=.15+.78*(1-(index-j)/91);
      line(X(p.x_m),Y(p.z_m),X(q.x_m),Y(q.z_m),blue,2);
    }
    g.globalAlpha=1;
    const x=X(f.x_m),y=Y(f.z_m);
    g.beginPath();g.arc(x,y,Math.min(scale*f.radius_m,h),0,2*Math.PI);
    g.fillStyle="#77b7fe20";g.fill();g.strokeStyle=blue;g.lineWidth=1;g.stroke();
    dot(x,y,5,blue);dot(x,y,2,"#11151c");
    const ty=y>bottom-30?y-18:y+20;
    label(published?"Recorded":"Track",Math.min(right-26,Math.max(left+30,x)),ty,ink,"center");
  } else if(!published && !model) {
    const x=X((geom.x_min+geom.x_max)/2);
    label("Search area",x,Y((geom.z_min+geom.z_max)/2),muted,"center");
  }
  if(model){
    const alt=model.frames[index],truth=data.simulated_reference.slots[index];
    if(alt.x_m!==null){
      const x=X(alt.x_m),y=Y(alt.z_m),amber="#e5b75e";
      for(const i of [-1,1])for(const j of [-1,1])line(x+i*8,y,x,y+j*8,amber,2.5);
    }
    if(truth?.[1]){
      const x=X(truth[2]),y=Y(truth[3]),green="#66c6a6";
      line(x-6,y,x+6,y,green,2.5);line(x,y-6,x,y+6,green,2.5);
    }
  }
  rect(sx-8,sy-3,16,9,ink);rect(sx-4,sy-6,8,4,ink);
  label("Sensor",sx,sy+19,ink,"center");
}
function intensity(n) {
  const t=Math.min(1,Math.abs(n)),a=n<0?[184,126,70]:[96,168,248];
  return 'rgb('+a.map((c,i)=>Math.round([26,27,31][i]+(c-[26,27,31][i])*t)).join(',')+')';
}
function clean(n){return Number.isInteger(n)?n:String(Math.round(n*10)/10)}
function histogramPlots(data,f,zone,signal,hover,other=null) {
  const {w,h,line,label,rect}=panel("heat"), p=panel("trace"), bins=data.settings.bins;
  const left=39,gap=(w-left-5)/bins,row=(h-6)/16;
  const bg=data.backgrounds[f.calibration], delta=signal==="delta" && bg;
  if(!f.hist){
    label("No histogram received",w/2,h/2,muted,"center");
    return {value:"Missing frame",caption:"No samples",delta:false};
  }
  const a=f.hist.map((r,z)=>r.map((x,b)=>x-(delta?bg[z][b]:0)));
  const values=a.flat().map(Math.abs).sort((x,y)=>x-y);
  const limit=Math.max(1,values[Math.floor(values.length*(delta?.992:.998))]);
  for(let j=0;j<16;j++){
    if((j%4===0&&Math.abs(j-zone)>1)||j===zone||j===15&&zone<14)label(j,left-9,(j+.5)*row+3,j===zone?ink:muted,"right");
    a[j].forEach((v,i)=>rect(left+i*gap,j*row+3,Math.max(1,gap-.7),row-.65,intensity(v/limit)));
  }
  for(const y of [zone*row+2.5,(zone+1)*row+2.5])line(left,y,w-5,y,"#e3ecf6",1);
  rect(left-5,zone*row+3,3,row-1,blue);
  const trace=a[zone];
  const pair=other?.frames[f.seq];
  const overlay=pair?pair.hist[zone].map((x,b)=>x-(delta?other.backgrounds[pair.calibration][zone][b]:0)):[];
  const high=Math.max(1,...trace,...overlay),low=Math.min(0,...trace,...overlay);
  const d=(high-low)/3, power=10**Math.floor(Math.log10(d));
  const step=[1,2,2.5,5,10].find(x=>x*power>=d)*power;
  const top=Math.ceil(high/step)*step, base=Math.floor(low/step)*step;
  const X=i=>left+(i+.5)*gap, Y=v=>9+(top-v)/(top-base)*(p.h-31);
  for(let i=base;i<=top+.001;i+=step){
    const y=Y(i);
    p.line(left,y,w-5,y,i===0?"#4a505b":grid);
    p.label(Math.abs(i)>=10000?(i/1000).toFixed(0)+"k":clean(i),left-6,y,muted,"right");
  }
  for(let i=0;i<bins;i+=bins/(w<430?4:6)){
    const j=Math.round(i);
    p.label(j,X(j),p.h-7,muted,"center");
  }
  p.label("Bin",w-4,p.h-7,muted,"right");
  if(overlay.length){
    p.g.save();p.g.setLineDash([4,3]);
    for(let i=1;i<bins;i++)p.line(X(i-1),Y(overlay[i-1]),X(i),Y(overlay[i]),"#e5b75e",1.5);
    p.g.restore();
  }
  for(let i=1;i<bins;i++)p.line(X(i-1),Y(trace[i-1]),X(i),Y(trace[i]),blue,1.7);
  const b=hover??trace.indexOf(Math.max(...trace));
  p.line(X(b),5,X(b),p.h-22,"#797e8a");
  if(overlay.length)p.dot(X(b),Y(overlay[b]),3,"#e5b75e");
  p.dot(X(b),Y(trace[b]),3,ink);
  line(X(b),0,X(b),h,"#e1ecf88c");
  return {delta,compare:overlay.length?"Bin "+b+" · "+clean(overlay[b]):null, value:(hover===null?"Peak":"Bin")+" "+b+" · "+clean(trace[b]),
    caption:(delta?"Empty subtracted":"As recorded")+" · "+(data.settings.unit==="simulated_counts"?"simulated counts":data.settings.unit),
    limit:clean(limit)};
}
function stripPlot(data,index,other=null) {
  const {w,h,line,label,rect}=panel("strip"),n=data.frames.length;
  const gap=(w-2)/n;
  data.frames.forEach((f,i)=>rect(1+i*gap,other?8:12,gap+.45,other?12:20,Palette[f.state]));
  if(other)other.frames.forEach((f,i)=>rect(1+i*gap,24,gap+.45,12,Palette[f.state]));
  const x=1+(index+.5)*gap;
  line(x,4,x,40,ink,2);rect(x-3,3,6,4,ink);
  const count=w>750?8:w>450?6:4;
  for(let i=0;i<=count;i++){
    const slot=Math.round((n-1)*i/count),x=1+(w-2)*i/count;
    label("#"+slot,x,h-12,muted,i===0?"left":i===count?"right":"center");
  }
}
function offlinePlot(result) {
  const {w,h,rect,label,line}=panel("image");
  if(!result){label("No interval reconstructed",w/2,h/2,muted,"center");return;}
  const side=Math.min(w-60,h-45),s=side/25,left=(w-side+20)/2;
  result.image.forEach((r,j)=>r.forEach((v,i)=>rect(left+s*i,14+j*s,s+.25,s+.25,intensity(Math.max(0,v)/Math.max(6,result.peak_score)))));
  for(let i=0;i<=24;i+=6){
    const x=left+(i+.5)*s,y=14+(i+.5)*s;
    label(result.grid_m[0][i][0].toFixed(2),x,side+30,muted,"center");
    label(result.grid_m[i][0][1].toFixed(2),left-6,y,muted,"right");
  }
  if(result.estimate_m){
    const x=result.grid_m[0].findIndex(p=>p[0]===result.estimate_m[0]);
    const z=result.grid_m.findIndex(r=>r[0][1]===result.estimate_m[1]);
    line(left+x*s-4,14+(z+.5)*s,left+(x+1)*s+4,14+(z+.5)*s,ink);
    line(left+(x+.5)*s,14+z*s-4,left+(x+.5)*s,14+(z+1)*s+4,ink);
  }
}
function visitPlot(id,image,bins){
  const {w,h,label,rect}=panel(id);
  const cells=(w-35)/bins.length,rows=(h-28)/image.length;
  for(let j=0;j<image.length;j++){
    if(j%4===0||j===15)label(j,21,(j+.5)*rows+2,muted,"right");
    image[j].forEach((value,i)=>rect(28+cells*i,2+rows*j,cells-1,rows-1,intensity(value/8)));
  }
  for(let i=0;i<bins.length;i+=4)label(bins[i],28+cells*(i+.5),h-9,muted,"center");
}

function minutePlot(pair,level,selected){
  const {w,line,rect,label}=panel("minutePlot"),left=w<560?76:135;
  const step=(w-left-14)/60,bw=Math.max(1,step-1);
  const bars=["Motion","Empty","Sequential","Empty"];
  for(let j=0;j<4;j++){
    const m=Math.floor(j/2),y=11+45*j+(j>1?10:0),row=pair[level][m];
    label(bars[j],left-9,y+18,j%2?muted:ink,"right");
    for(let i=0;i<60;i++){
      const x=left+i*step;
      rect(x,y,bw,35,"#25282e");
      if(j%2){
        const n=pair.empty[m].seconds[i];
        if(n)rect(x,y+35-1.4*n,bw,1.4*n,"#f18b99");
      }else{
        const hits=1.4*row.hits[i],far=1.4*row.far[i];
        if(hits)rect(x,y+35-hits,bw,hits,blue);
        if(far)rect(x,y+35-hits-far,bw,far,"#e5b75e");
      }
    }
  }
  for(let j=0;j<=60;j+=w<480?15:10)label(j+" s",left+step*j,215,muted,j===60?"right":j?"center":"left");
  const x=left+selected*step;
  for(const pos of [x-.5,x+bw+.5])line(pos,8,pos,194,ink,1.5);
  rect(x-1,5,bw+2,3,ink);
}

function onsetScale(width){
  const left=width<520?78:160;
  return {left,step:(width-left-12)/44};
}

// All columns have the same denominators. A gap denotes an inapplicable measure.
function onsetPlot(rows,metric,offset){
  const {w,line,rect,label}=panel("onsetPlot"),{left,step}=onsetScale(w);
  const names=w<520?["Fixed","Expanded","Contrast","Level +","Contrast +"]:
    ["Fixed","Expanded","Contrast","Level + panel","Contrast + panel"];
  const color=metric==="false"?"#f18b99":metric==="identified"?"#66c6a6":blue;
  const start=left+8*step,tick=left+(offset+8.5)*step;
  rect(left,24,8*step,221,"#21252c");
  label("Source begins",start+5,11,"#efc271");
  rows.forEach((row,j)=>{
    const values=row[metric],y=26+j*45;
    const base=metric==="false"?row.empty:row.present;
    label(names[j],left-10,y+19,values?ink:muted,"right");
    if(values){
      values.forEach((value,i)=>{
        if(value==null)return;
        const x=left+i*step,b=Math.max(1,step-1);
        rect(x,y,b,36,"#2a2e34");
        if(value)rect(x,y+36*(1-value/base),b,36*value/base,color);
      });
    }else label("No selector",start+8,y+18,muted);
  });
  line(start-.5,23,start-.5,245,"#efc271",1.2);
  line(tick,metric==="identified"?113:23,tick,245,ink,1.5);
  for(const t of [-8,0,8,16,24,35]){
    label(String(t),left+(t+8.5)*step,259,t===0?"#efc271":muted,t===35?"right":"center");
  }
}
