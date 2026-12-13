import {FilesetResolver,PoseLandmarker,HandLandmarker,DrawingUtils} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
const $=id=>document.getElementById(id), canvas=$("view"), ctx=canvas.getContext("2d"), video=document.createElement("video");
const crop=document.createElement("canvas"); crop.width=crop.height=320; const cctx=crop.getContext("2d");
let model,pose,handVideo,handImage,history=[],stats={},frames=0,good=0,latest=null,speak=false,lastSpoken=0;
let ref=null; try{ref=JSON.parse(localStorage.getItem("ref"))}catch{}

// Must mirror norm()/feats() in train.py
export function norm(pts){
  const o=pts[0], p=pts.map(q=>[q[0]-o[0],q[1]-o[1],q[2]-o[2]]);
  const s=Math.hypot(p[9][0],p[9][1])||1, c=-p[9][1]/s, n=-p[9][0]/s;
  const r=p.map(([x,y,z])=>[c*x+n*y,-n*x+c*y,z]);
  const flip=r[5][0]>r[17][0]?-1:1;
  return r.flatMap(([x,y,z])=>[flip*x/s,y/s,z/s]);
}
function feats(hands){
  if(hands.length===1) return norm(hands[0]);
  const [a,b]=[...hands].sort((u,v)=>u[0][0]-v[0][0]);
  const s=Math.hypot(a[9][0]-a[0][0],a[9][1]-a[0][1])||1;
  return [...norm(a),...norm(b),...[0,8,12].flatMap(i=>[0,1,2].map(k=>(b[i][k]-a[i][k])/s))];
}
export function predict(m,x){
  m.W.forEach((W,l)=>{
    x=m.b[l].map((b,j)=>x.reduce((t,v,i)=>t+v*W[i][j],b));
    if(l<m.W.length-1) x=x.map(v=>Math.max(0,v));
  });
  const max=Math.max(...x), e=x.map(v=>Math.exp(v-max)), sum=e.reduce((a,b)=>a+b);
  const i=x.indexOf(max); return {name:m.classes[i],p:e[i]/sum};
}
const toPx=(lm,w,h,x0=0,y0=0)=>lm.map(q=>[x0+q.x*w,y0+q.y*h,q.z*w]);

function findHands(body){
  const W=video.videoWidth,H=video.videoHeight;
  const full=handVideo.detectForVideo(video,performance.now()).landmarks;
  if(full.length||!body) return full.map(l=>toPx(l,W,H));
  // Dancer is far away: zoom into each wrist found by the pose model
  const out=[];
  for(const [e,w] of [[13,15],[14,16]]){
    const E=body[e],P=body[w]; if(P.visibility<0.5) continue;
    const dx=(P.x-E.x)*W, dy=(P.y-E.y)*H, size=Math.max(120,Math.hypot(dx,dy)*1.8);
    const x0=P.x*W+dx*0.35-size/2, y0=P.y*H+dy*0.35-size/2;
    cctx.clearRect(0,0,320,320); cctx.drawImage(video,x0,y0,size,size,0,0,320,320);
    const r=handImage.detect(crop).landmarks[0];
    if(r) out.push(toPx(r,size,size,x0,y0));
  }
  return out;
}
function showMudra(hands){
  let best=null;
  if(hands.length===2){const r=predict(model[2],feats(hands)); if(r.p>0.85) best=r;}
  if(!best) for(const h of hands){const r=predict(model[1],norm(h)); if(!best||r.p>best.p) best=r;}
  history.push(best&&best.p>0.6?best.name:null); if(history.length>10) history.shift();
  const votes={}; history.forEach(n=>n&&(votes[n]=(votes[n]||0)+1));
  const top=Object.entries(votes).sort((a,b)=>b[1]-a[1])[0];
  $("mudra").textContent=top&&top[1]>=6?top[0].replace(/_/g," "):hands.length?"Hold the mudra steady":"No hand yet";
}
function angle(a,b,c){
  const u=[a.x-b.x,a.y-b.y,a.z-b.z],v=[c.x-b.x,c.y-b.y,c.z-b.z];
  const cos=(u[0]*v[0]+u[1]*v[1]+u[2]*v[2])/(Math.hypot(...u)*Math.hypot(...v));
  return Math.acos(Math.max(-1,Math.min(1,cos)))*180/Math.PI;
}
// lm: image landmarks (for levels and widths), w: 3D world landmarks (for joint angles)
function measure(lm,w){
  const P=i=>({x:lm[i].x*video.videoWidth,y:lm[i].y*video.videoHeight});
  const seen=(...i)=>i.every(k=>lm[k].visibility>0.6);
  const sw=Math.hypot(P(11).x-P(12).x,P(11).y-P(12).y)||1, m={};
  const tilt=(a,b)=>Math.atan2(Math.abs(P(a).y-P(b).y),Math.abs(P(a).x-P(b).x))*180/Math.PI;
  if(seen(11,12)) m.shoulders=tilt(11,12);
  if(seen(11,12,23,24)){
    m.hips=tilt(23,24);
    m.torso=Math.atan2(Math.abs(P(11).x+P(12).x-P(23).x-P(24).x),P(23).y+P(24).y-P(11).y-P(12).y)*180/Math.PI;
  }
  for(const [side,s,e,wr,h,k,a] of [["Left",11,13,15,23,25,27],["Right",12,14,16,24,26,28]]){
    if(seen(s,e,wr)){
      m["elbow"+side]=angle(w[s],w[e],w[wr]);
      m["wrist"+side]=(P(s).y-P(wr).y)/sw;   // + means above shoulder
      m["lift"+side]=(P(s).y-P(e).y)/sw;
    }
    if(seen(h,k,a)) m["knee"+side]=angle(w[h],w[k],w[a]);
  }
  if(seen(23,24,25,26)) m.turnout=Math.abs(P(25).x-P(26).x)/(Math.abs(P(23).x-P(24).x)||1);
  return m;
}
function rules(){
  const r=[["shoulders","Shoulders level",0,7,"Level your shoulders"],["hips","Hips level",0,8,"Level your hips"],["torso","Back upright",0,8,"Straighten your back"]];
  const legs=$("legs").value, knee={araimandi:[90,130],samapada:[165,180],muzhumandi:[15,75]}[legs];
  for(const S of ["Left","Right"]){
    if(knee) r.push(["knee"+S,S+" knee bend",...knee,legs==="samapada"?"Straighten your "+S+" knee":["Sit lower, bend the "+S+" knee","Rise a little on the "+S+" side"]]);
    if($("arms").value!=="off") r.push(
      ["elbow"+S,S+" arm throw",140,175,["Stretch the "+S+" arm out fully","Soften the "+S+" elbow"]],
      ["wrist"+S,S+" hand height",-0.3,0.25,["Raise the "+S+" hand","Lower the "+S+" hand"]],
      ["lift"+S,S+" elbow height",-0.4,0.1,["Lift the "+S+" elbow","Drop the "+S+" elbow"]]);
  }
  if(legs==="araimandi"||legs==="muzhumandi") r.push(["turnout","Knees opened out",1.8,9,"Open your knees to the sides"]);
  return r;
}
function judge(m){
  let pass=0,total=0,cue="";
  $("checks").innerHTML=rules().map(([key,label,lo,hi,fix])=>{
    const v=m[key]; if(v===undefined) return `<li>${label}: not in frame</li>`;
    if(ref&&ref[key]!==undefined){const t=/wrist|lift|turnout/.test(key)?0.2:key.startsWith("knee")||key.startsWith("elbow")?12:5; lo=ref[key]-t; hi=ref[key]+t;}
    const ok=v>=lo&&v<=hi; total++; pass+=ok;
    const msg=ok?"good":Array.isArray(fix)?fix[v<lo?0:1]:fix; if(!ok) cue=cue||msg;
    const s=stats[label]||(stats[label]=[0,0]); s[0]+=ok; s[1]++;
    const shown=/wrist|lift|turnout/.test(key)?v.toFixed(2):Math.round(v)+"°";
    return `<li class="${ok?"ok":"bad"}">${ok?"✓":"✗"} ${label} (${shown}): ${msg}</li>`;
  }).join("");
  if(!total) return;
  frames++; good+=pass/total;
  $("score").textContent=Math.round(100*good/frames)+"% correct this session";
  if(frames%30===0) $("report").innerHTML=Object.entries(stats).sort((a,b)=>a[1][0]/a[1][1]-b[1][0]/b[1][1]).slice(0,3).map(([k,[p,n]])=>`<li>${k}: right ${Math.round(100*p/n)}% of the time</li>`).join("");
  if(speak&&cue&&performance.now()-lastSpoken>4000){lastSpoken=performance.now(); speechSynthesis.speak(new SpeechSynthesisUtterance(cue));}
}
let lastTime=-1;
function loop(){
  requestAnimationFrame(loop);
  if(video.currentTime===lastTime) return; lastTime=video.currentTime;
  const W=canvas.width=video.videoWidth,H=canvas.height=video.videoHeight;
  const res=pose.detectForVideo(video,performance.now()), body=res.landmarks[0];
  const hands=findHands(body);
  // Mirror only the display; analysis uses the raw frame
  ctx.save(); ctx.translate(W,0); ctx.scale(-1,1); ctx.drawImage(video,0,0);
  const draw=new DrawingUtils(ctx);
  if(body) draw.drawConnectors(body,PoseLandmarker.POSE_CONNECTIONS,{color:"#e8b23a",lineWidth:3});
  hands.forEach(h=>draw.drawConnectors(h.map(p=>({x:p[0]/W,y:p[1]/H,z:0})),HandLandmarker.HAND_CONNECTIONS,{color:"#4cc38a",lineWidth:2}));
  ctx.restore();
  showMudra(hands);
  latest=body?measure(body,res.worldLandmarks[0]):null;
  if(latest) judge(latest); else $("checks").innerHTML="<li>Step back until your whole body is in frame.</li>";
}
$("start").onclick=async()=>{
  $("start").disabled=true;
  try{
    $("status").textContent="Asking for camera access…";
    video.srcObject=await navigator.mediaDevices.getUserMedia({video:{width:1280,height:720,facingMode:"user"}});
    video.muted=true; video.playsInline=true; await video.play();
    $("status").textContent="Loading models (first time takes a moment)…";
    model=await (await fetch("model.json")).json();
    const fs=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    const base="https://storage.googleapis.com/mediapipe-models/";
    const opt=(path,extra)=>({baseOptions:{modelAssetPath:base+path,delegate:"GPU"},...extra});
    pose=await PoseLandmarker.createFromOptions(fs,opt("pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",{runningMode:"VIDEO",numPoses:1}));
    const hp="hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
    handVideo=await HandLandmarker.createFromOptions(fs,opt(hp,{runningMode:"VIDEO",numHands:2}));
    handImage=await HandLandmarker.createFromOptions(fs,opt(hp,{runningMode:"IMAGE",numHands:1}));
    $("status").textContent=ref?"Running, using your saved reference.":"Running with default angle ranges.";
    loop();
  }catch(e){$("status").textContent="Could not start: "+e.message+". Allow camera access and open over https or localhost."; $("start").disabled=false;}
};
$("ref").onclick=()=>{
  let n=5; const t=setInterval(()=>{
    $("status").textContent="Hold your best pose: "+n;
    if(n--) return; clearInterval(t);
    if(!latest){$("status").textContent="No body detected. Start the camera and try again.";return;}
    ref=latest; try{localStorage.setItem("ref",JSON.stringify(ref))}catch{}
    $("status").textContent="Reference saved.";
  },1000);
};
$("clear").onclick=()=>{ref=null; try{localStorage.removeItem("ref")}catch{} $("status").textContent="Using default angle ranges.";};
$("voice").onclick=()=>{speak=!speak; $("voice").textContent="Voice cues: "+(speak?"on":"off");};
$("reset").onclick=()=>{stats={};frames=good=0;$("score").textContent="Not started";$("report").innerHTML="";};
$("legs").onchange=$("arms").onchange=()=>{ref=null;stats={};frames=good=0;$("status").textContent="Position changed. Save a new reference if you like.";};
