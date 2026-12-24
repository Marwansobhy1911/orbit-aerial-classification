// Orthographic screen rays intersect a sphere with day, night and cloud maps.
// Texture attribution: Solar System Scope, CC BY 4.0. See README.md.
(() => {
const ui=document.querySelector('.orb');
const textureUrls=['/day.webp','/lights.webp','/clouds.webp'];
const state={lon:40,lat:23};
const clamp=a=>Math.max(0,Math.min(1,a)), PI=Math.PI, rad=PI/180;
let maps, stars;
async function getTexture(url){
 const img=new Image();img.src=url;await img.decode();const tmp=document.createElement('canvas');tmp.width=img.width;tmp.height=img.height;
 const ctx=tmp.getContext('2d',{willReadFrequently:true});ctx.drawImage(img,0,0);return {w:img.width,h:img.height,d:ctx.getImageData(0,0,img.width,img.height).data}
}
function mixPix(arr,n,w,fx,fy,ch){
 const j=n+ch,j2=j+w*4;
 return (1-fy)*((1-fx)*arr[j]+fx*arr[j+4])+fy*((1-fx)*arr[j2]+fx*arr[j2+4])
}
function halo(ctx,x,y,w,h,stops,angle=0){
 ctx.save();ctx.translate(x,y);ctx.rotate(angle);ctx.scale(w,h);const g=ctx.createRadialGradient(0,0,0,0,0,1);for(const [r,c] of stops)g.addColorStop(r,c);ctx.fillStyle=g;ctx.fillRect(-1,-1,2,2);ctx.restore()
}
function seeded(seed){return ()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296}}
function sky(ctx,w,h){
 const rand=seeded(7349);
 ctx.fillStyle='#030811';ctx.fillRect(0,0,w,h);

 halo(ctx,w*.5,h*.51,w*.84,h*.92,[[0,'#102644'],[1,'#05132500']]);
 ctx.globalCompositeOperation='lighter';
 const alpha=.011;
 for(let j=0;j<100;j++){
  const x=rand()*w,y=h*(.77-.7*x/w)+(rand()+rand()-1)*h*.25;
  halo(ctx,x,y,w*(.05+.13*rand()),h*(.04+.08*rand()),[[0,'rgba(70,94,140,'+alpha+')'],[1,'rgba(4,8,31,0)']],-.44);
 }
 for(let j=0;j<Math.floor(w*h/216);j++){
  const x=rand()*w,y=rand()*h,v=rand()**6,a=.14+rand()*.65;
  const r=(.18+.7*v);
  ctx.fillStyle='rgba('+(rand()<.75?'202,226,255':'253,247,228')+','+a+')';ctx.beginPath();ctx.arc(x,y,r,0,PI*2);ctx.fill();
  if(v>.94)halo(ctx,x,y,4.2,4.2,[[0,'#a8ccff68'],[.3,'#659dff20'],[1,'#659dff00']])
 }
 ctx.globalCompositeOperation='source-over'
}
function terra(quick=false){
 const c=ui.querySelector('canvas'),w=ui.clientWidth,h=ui.clientHeight;
 if(!w||!h)return;
 const small=w<=620;
 const res=quick?Math.min(.78,Math.sqrt(190000/(w*h))):Math.min(1.65,1880/w,Math.sqrt(3300000/(w*h)));
 const width=Math.max(1,Math.round(w*res)),height=Math.max(1,Math.round(h*res));
 if(c.width!==width||c.height!==height){c.width=width;c.height=height}
 const ctx=c.getContext('2d',{alpha:false});
 if(!ctx){globe.hidden=true;return}
 if(!stars||stars.width!==width||stars.height!==height){
  stars=document.createElement('canvas');
  stars.width=width;stars.height=height;
  const back=stars.getContext('2d');back.scale(res,res);sky(back,w,h);
 }
 ctx.resetTransform();ctx.drawImage(stars,0,0);ctx.scale(res,res);
 if(!maps)return;
 const R=small?Math.min(337,w*.73):Math.min(.494*w,.80*h);
 const cx=small?.81*w:Math.min(.916*w,.84*w+.12*R),cy=small?R+74:R+Math.min(100,.13*h);
 const {lon,lat}=state,tilt=-.2,D=2.9,Lx=-.493,Ly=.435,Lz=-.753;
 const sunA=-2.425;
 const sunX=cx+Math.cos(sunA)*R,sunY=cy+Math.sin(sunA)*R;
 const ca=Math.cos(lat*rad),sa=Math.sin(lat*rad),ct=Math.cos(tilt),st=Math.sin(tilt),F=Math.sqrt(D*D-1);
 const [land,lit,cloud]=maps;
 const pad=Math.min(R*.53,300),left=Math.max(0,Math.floor((cx-R-pad)*res)),topY=Math.max(0,Math.floor((cy-R-pad)*res));
 const W=Math.min(c.width,Math.ceil((cx+R+pad)*res))-left,H=Math.min(c.height,Math.ceil((cy+R+pad)*res))-topY;
 if(W<=0||H<=0)return;
 const layer=ctx.getImageData(left,topY,W,H),px=layer.data;
 const noise=seeded(123);
 for(let py=0;py<H;py++){
  const sy=(cy-(py+topY+.5)/res)/R;
  for(let ix=0;ix<W;ix++){
   const sx=((ix+left+.5)/res-cx)/R;
   const d2=sx*sx+sy*sy,j=4*(py*W+ix);
   const rim=clamp((sx*Lx+sy*Ly)/(.66));
   const rimLight=.065+.95*rim;
   if(d2>=1){
    const z=(Math.sqrt(d2)-1);
    if(z>.48)continue;
    const haze=(Math.exp(-z*11)*.22+Math.exp(-z*42)*.58+Math.exp(-z*185)*.9)*rimLight;
    const fringe=Math.exp(-z*365)*rimLight;
    px[j]+=haze*28+fringe*95;
    px[j+1]+=haze*106+fringe*121;
    px[j+2]+=haze*233+fringe*105;continue;
   }
   const mu=Math.sqrt(1-d2),t=F*F/(D+mu),x=sx*t/F,y=sy*t/F,z=D-t;
   const tx=ct*x-st*y,ty=st*x+ct*y;
   const u=(1.5+lon/360+Math.atan2(tx,z*ca-ty*sa)/(2*PI))%1,v=.5-Math.asin(Math.min(1,Math.max(-1,ty*ca+z*sa)))/PI;
   const dx=u*(land.w-1.001),dy=v*(land.h-1.001),ox=dx|0,oy=dy|0,m=4*(oy*land.w+ox),fx=dx-ox,fy=dy-oy;
   let red=mixPix(land.d,m,land.w,fx,fy,0),green=mixPix(land.d,m,land.w,fx,fy,1),blue=mixPix(land.d,m,land.w,fx,fy,2);
   const aa=u*(cloud.w-1.001),bb=v*(cloud.h-1.001),cn=4*((bb|0)*cloud.w+(aa|0));
   let clouds=clamp(mixPix(cloud.d,cn,cloud.w,aa%1,bb%1,0)/200);
   const diffuse=x*Lx+y*Ly+z*Lz;
   const sun=clamp(diffuse*1.28+.076);
   const direct=Math.pow(sun,.62);
   const sea=clamp((blue-red)*.022);
   const spec=sea*(1-clouds)*Math.pow(Math.max(0,(diffuse+mu)/Math.sqrt(2*(1+Lz))),44);
   const nightMix=clamp(.38-diffuse*4.1);
   const lx=u*(lit.w-1.001),ly=v*(lit.h-1.001);
   let lum=mixPix(lit.d,4*((ly|0)*lit.w+(lx|0)),lit.w,lx%1,ly%1,0);
   const lights=Math.pow(Math.max(0,lum-10)/245,1.22)*nightMix*(1-clouds*.65);
   const relief=clamp((clouds-.02)*1.22);
   const blueEdge=Math.pow(1-mu,2.9)*rimLight;
   const air=(.35+.65*rimLight)*Math.pow(1-mu,1.6);
   const base=.082;
   const reflection=spec*67,grain=(noise()-.5)*(2+clouds*7+lights*16);
   const shadow=1-relief*.88;
   let rr=(Math.max(4,red-15)*.95*shadow+relief*244)*direct+reflection;
   let gg=(Math.max(11,green-9)*.98*shadow+relief*245)*direct+reflection;
   let bl=(blue*1.17*shadow+relief*257)*direct+reflection;
   const grey=(red*.21+green*.49+blue*.3)*shadow+relief*210;
   const dark=(.42+.58*rimLight)*base*grey;
   const glint=Math.exp(-mu*14)*rimLight;
   const cut=1-blueEdge*.56;
   const towns=lights*1.78;
   px[j]=2+rr*cut+dark*.42+towns*295+air*16+blueEdge*52+glint*133+grain;
   px[j+1]=5+gg*cut+dark*.96+towns*186+air*54+blueEdge*106+glint*130+grain;
   px[j+2]=11+bl*cut+dark*1.85+towns*77+lights*lights*43+air*108+blueEdge*168+glint*100+grain;
  }
 }
 ctx.putImageData(layer,left,topY);
 ctx.globalCompositeOperation='lighter';
 const a=R*.58,b=R*.53;
 halo(ctx,sunX,sunY,a,b,[[0,'#e8faff'],[.08,'#a8ecff9a'],[.26,'#51b3ff72'],[.6,'#327aff22'],[1,'#1d4bff00']]);
 halo(ctx,sunX,sunY,18,11,[[0,'#ffffff'],[.22,'#ffffff'],[.45,'#94caffaa'],[1,'#99ccff00']]);
 halo(ctx,sunX,sunY,R*.5,1.6,[[0,'#fff'],[.38,'#71acff33'],[1,'#aaddff00']]);
 ctx.globalCompositeOperation='source-over';
}
let raf,drag;
function redraw(fast=false){
 cancelAnimationFrame(raf);
 raf=requestAnimationFrame(()=>terra(fast));
}
const globe=ui.querySelector('.globe');
function turn(dl,dt,fast){
 state.lon=((state.lon+dl)%360+360)%360;
 state.lat=Math.max(-70,Math.min(70,state.lat+dt));
 redraw(fast)
}
globe.onpointerdown=e=>{
 if(!e.isPrimary||e.button!==0||e.target.closest('.rotate'))return;
 globe.setPointerCapture(e.pointerId);
 drag=[e.clientX,e.clientY,e.pointerId]
};
globe.onpointermove=e=>{
 if(!drag||drag[2]!==e.pointerId)return;
 turn((drag[0]-e.clientX)*.36,(e.clientY-drag[1])*.35,true);
 drag=[e.clientX,e.clientY,e.pointerId]
};
globe.onpointerup=globe.onpointercancel=globe.onlostpointercapture=e=>{
 if(drag&&drag[2]===e.pointerId){drag=null;redraw()}
};
globe.onkeydown=e=>{
 const steps={ArrowLeft:[-20,0],ArrowRight:[20,0],ArrowUp:[0,12],ArrowDown:[0,-12]};
 if(Object.hasOwn(steps,e.key)){e.preventDefault();turn(...steps[e.key],false)}
};
globe.querySelectorAll('button').forEach((el,i)=>el.onclick=()=>turn(i?30:-30,0,false));
new ResizeObserver(()=>redraw()).observe(ui);
globe.hidden=true;
async function loadMaps(retry=true){
 try{
  maps=await Promise.all(textureUrls.map(getTexture));
  globe.hidden=false;redraw();
 }catch{
  globe.hidden=true;redraw();
  if(retry)setTimeout(()=>loadMaps(false),2000);
 }
}
loadMaps();
})();
