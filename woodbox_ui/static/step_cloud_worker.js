'use strict';
// One frame per worker. All colours and picking use the same working-grid PLY
// vertices that entered the geometry checks. A missing vertex never gets drawn.
let w,h,N,X,Y,Z,L,labels,masks,base,K,ready=false,stage,view,pivot,paint,drawn,task;
let selected=0,valid=0;
async function load(src){
  try{
    const res=await fetch(src.url);
    if(!res.ok)throw Error('读取点云失败');
    const buf=await res.arrayBuffer(), d=new DataView(buf);
    w=d.getUint32(4,true);h=d.getUint32(8,true);N=w*h;
    const m=d.getUint32(12,true), size=Math.ceil(N/8);
    if(d.getUint32(0,true)!==0x31534257||src.shape[0]!==h||src.shape[1]!==w||
      buf.byteLength!==16+15*N+m*(2+size))throw Error('测量网格不一致');
    X=new Float32Array(buf,16,N);Y=new Float32Array(buf,16+4*N,N);Z=new Float32Array(buf,16+8*N,N);
    L=new Uint8Array(buf,16+14*N,N);labels=new Uint16Array(buf,16+12*N,N);
    K=src.K;masks=new Map();
    for(let n=0;n<m;n++){
      const p=16+15*N+n*(2+size);
      masks.set(d.getUint16(p,true),new Uint8Array(buf,p+2,size));
    }
    // Simple eye-dome lighting from neighbouring measurements. This is a
    // display-only cue, never part of acceptance or surface recovery.
    const [near,far]=src.range;
    base=new Float32Array(N);
    for(let i=0;i<N;i++){
      const z=Z[i];if(!z)continue;
      valid++;
      let edge=0;
      if(i%w>=3&&Z[i-3])edge+=Math.max(0,z-Z[i-3]);
      if(i%w<w-3&&Z[i+3])edge+=Math.max(0,z-Z[i+3]);
      if(i>=3*w&&Z[i-3*w])edge+=Math.max(0,z-Z[i-3*w]);
      if(i<N-3*w&&Z[i+3*w])edge+=Math.max(0,z-Z[i+3*w]);
      const f=Math.max(0,Math.min(1,(far-z)/Math.max(far-near,1)));
      base[i]=(.5+.39*L[i]/255+.16*f)*(.47+.53*Math.exp(-.013*edge));
    }
    ready=true;schedule();
  }catch(e){postMessage({error:e.message})}
}
function region(paths){
  const c=new OffscreenCanvas(w,h).getContext('2d');
  c.beginPath();
  for(const path of paths||[]){
    if(!path.length)continue;
    c.moveTo(...path[0]);for(let i=1;i<path.length;i++)c.lineTo(...path[i]);
    c.closePath();
  }
  c.fill('evenodd');
  return c.getImageData(0,0,w,h).data;
}
function tint(){
  const {k,key,raw,removed,plane,quad,review}=stage;
  const saved=masks.get(key), polygon=k===1||k===2&&!saved?region(raw):null;
  const board=k>=7&&quad?region([quad]):null;
  const occlusions=k===8?review?.regions?.filter(r=>r.paths).map(r=>[region(r.paths),r.reason==='neighbor_step'])||[]:[];
  const shades=new Uint8ClampedArray(4*N);
  paint=new Uint32Array(shades.buffer);
  let sumX=0,sumY=0,sumZ=0,active=0;
  for(let i=0;i<N;i++){
    if(!Z[i])continue;
    const j=i*4;
    const target=k===10?labels[i]===key:polygon?polygon[j+3]>127:saved&&(saved[i>>3]&(128>>(i&7)));
    if(target){active++;sumX+=X[i];sumY+=Y[i];sumZ+=Z[i]}
    let r=170,g=188,b=203,shade=base[i]*(k===0?1:.54);
    if(k===10&&labels[i]){
      const c=stage.colors[labels[i]]||[70,190,173];
      r=c[0];g=c[1];b=c[2];shade=base[i]*(target?1.32:.88);
    }else if(k!==10&&k>0&&target&&(k<7||board?.[j+3])){
      r=51;g=216;b=181;shade=base[i]*1.17;
      if(k===2&&removed){r=255;g=117;b=98}
      if(k===3){r=114;g=193;b=249}
      if(k===4&&plane){
        const error=Math.abs(X[i]*plane[0]+Y[i]*plane[1]+Z[i]*plane[2]+plane[3]);
        if(error>stage.planeGate){r=242;g=179;b=79}
      }
      if((k===9||k===8)&&stage.withheld){r=247;g=184;b=71}
    }
    if(k===7&&board&&board[j+3]&&plane){
      const z=X[i]*plane[0]+Y[i]*plane[1]+Z[i]*plane[2]+plane[3];
      if(target&&z>=-12&&z<=38){r=48;g=214;b=155}
      else{r=251;g=109;b=87}
      shade=base[i]*1.08;
    }
    if((k===8||k===9)&&board&&board[j+3]&&plane){
      const z=X[i]*plane[0]+Y[i]*plane[1]+Z[i]*plane[2]+plane[3];
      if(z< -12||z>38){r=170;g=188;b=203;shade=base[i]*.54}
      if(z>45){
        for(const [pixels,step] of occlusions)if(pixels[j+3]){
          r=255;g=step?170:80;b=step?38:63;shade=1;break;
        }
      }
    }
    shades[j]=r*shade;shades[j+1]=g*shade;shades[j+2]=b*shade;shades[j+3]=255;
  }
  pivot=active?[sumX/active,sumY/active,sumZ/active]:[0,0,stage.z];
  selected=active;
}
function camera(v){
  const co=Math.cos(v.yaw),si=Math.sin(v.yaw),cp=Math.cos(v.pitch),sp=Math.sin(v.pitch);
  const [x,y,z]=pivot,scale=v.zoom;
  const a=[co,0,si,x-co*x-si*z];
  const b=[si*sp,cp,-co*sp,y-si*sp*x-cp*y+co*sp*z];
  const c=[-si*cp,sp,co*cp,z+si*cp*x-sp*y-co*cp*z];
  const u=a.map((q,i)=>(q*K[0][0]+b[i]*K[1][0])*scale);
  const t=b.map((q,i)=>(q*K[1][1]+a[i]*K[0][1])*scale);
  const dx=w/2+(K[2][0]-w/2)*scale+v.dx*w,dy=h/2+(K[2][1]-h/2)*scale+v.dy*h;
  return {u,t,c,dx,dy};
}
function render(){
  task=null;
  if(!ready||!stage||!view)return;
  if(!paint)tint();
  const v=view,C=camera(v),{u,t,c,dx,dy}=C;
  const px=new Uint32Array(N),idx=new Int32Array(N);
  px.fill(0xff1e1a17);idx.fill(-1);
  const depth=new Float32Array(N);depth.fill(Infinity);
  const home=!v.yaw&&!v.pitch&&v.zoom===1&&!v.dx&&!v.dy;
  if(home){
    // Exact raster identity, including sampling offsets at image edges.
    for(let i=0;i<N;i++)if(Z[i]){idx[i]=i;px[i]=paint[i]}
  }else{
    for(let i=0;i<N;i++){
      const z=Z[i];if(!z)continue;
      const x=X[i],y=Y[i];
      const d=c[0]*x+c[1]*y+c[2]*z+c[3];if(d<=0)continue;
      const a=Math.round(dx+(u[0]*x+u[1]*y+u[2]*z+u[3])/d);
      const b=Math.round(dy+(t[0]*x+t[1]*y+t[2]*z+t[3])/d);
      if(a<0||b<0||a>=w||b>=h)continue;
      const j=b*w+a;
      if(d<depth[j]){idx[j]=i;depth[j]=d;px[j]=paint[i]}
    }
  }
  drawn={idx,seq:v.seq};
  postMessage({seq:v.seq,stamp:stage.stamp,home,C,valid,selected,pixels:px.buffer},[px.buffer]);
}
function schedule(){if(!task)task=setTimeout(render,0)}
onmessage=({data:m})=>{
  if(m.type==='source')return load(m);
  if(m.type==='step'){stage=m;paint=null;view=null}
  if(m.type==='view'){view=m;schedule()}
  if(m.type==='pick'&&drawn?.seq===m.seq){
    const i=drawn.idx[m.i];
    postMessage({seq:m.seq,pick:i>=0?[X[i],Y[i],Z[i]]:null});
  }
};

