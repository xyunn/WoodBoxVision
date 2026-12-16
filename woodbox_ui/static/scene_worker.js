'use strict';
// One worker per displayed frame. Keep the original, aligned XYZ (metres) at source
// resolution. The first interleaved tile is also a low-latency navigation preview.
const order=[0,10,2,8,5,15,7,13,1,11,3,9,4,14,6,12];
let source, view, parts=[], instances, instancePending=false, loading=false, failure='';
let visible=true, task, last, cameraZ=1, loaded=0;
const send=(msg)=>postMessage(msg);
function progress(){
  send({type:'progress',received:parts.length,loaded,failed:failure,instanceCount:instances?.valid});
}
function parse(buf,part){
  const [height,width]=source.shape;
  const n=Math.ceil((height-(part>>2))/4)*Math.ceil((width-part%4)/4);
  if(buf.byteLength!==20*n)throw Error('点云分片长度异常');
  const x=new Float32Array(buf,0,n),y=new Float32Array(buf,4*n,n),z=new Float32Array(buf,8*n,n);
  const rgba=new Uint8Array(buf,12*n,4*n),ids=new Uint16Array(buf,16*n,2*n);
  let valid=0;
  for(let i=0;i<n;i++)if(z[i]>0)valid++;
  return {x,y,z,rgba,ids,valid,part};
}
async function fetchPart(i){
  const res=await fetch(source.url+i,{cache:'no-store'});
  if(!res.ok)throw Error('点云分片读取失败（'+res.status+'）');
  return parse(await res.arrayBuffer(),i);
}
async function load(){
  if(loading||failure||!visible||parts.length===16||view?.only)return;
  loading=true;
  try{
    while(visible&&!view?.only&&parts.length<16){
      // One quick first tile, then limited concurrency across the SSH tunnel.
      const group=order.slice(parts.length,parts.length+(parts.length?3:1));
      const arrived=await Promise.all(group.map(fetchPart));
      for(const p of arrived){parts.push(p);loaded+=p.valid}
      progress();schedule();
    }
  }catch(e){failure=e.message;progress()}
  finally{loading=false}
}
async function loadInstances(){
  if(instances||instancePending)return;
  instancePending=true;
  try{
    const response=await fetch(source.ply);
    if(!response.ok)throw Error('读取实例 PLY 失败');
    const buf=await response.arrayBuffer(),head=new TextDecoder().decode(buf.slice(0,1024));
    const e=head.indexOf('end_header\n'),n=Number(head.match(/element vertex (\d+)/)?.[1]);
    if(e<0||!Number.isInteger(n)||buf.byteLength!==e+11+24*n)throw Error('实例 PLY 格式不符');
    const data=new DataView(buf,e+11);
    const x=new Float32Array(n),y=new Float32Array(n),z=new Float32Array(n),rgba=new Uint8Array(n*4),ids=new Uint16Array(n*2);
    for(let i=0;i<n;i++){
      const j=i*24;
      x[i]=data.getFloat32(j,true)*.001;y[i]=data.getFloat32(j+4,true)*.001;z[i]=data.getFloat32(j+8,true)*.001;
      ids[2*i]=ids[2*i+1]=data.getUint16(j+15,true);
      for(let k=0;k<3;k++)rgba[4*i+k]=data.getUint8(j+17+k);
    }
    instances={x,y,z,ids,rgba,valid:n};
    progress();schedule();
  }catch(e){send({type:'instanceError',message:e.message})}
  finally{instancePending=false}
}
// Keep orientation, zoom, and image aspect independent of the point subset.
// At neutral rotation this is the calibrated camera perspective.
function project(view){
  const {width:W,height:H,theta,phi,zoom,dx,dy,pivot}=view;
  const {K,working:[h,w]}=source;
  const s=Math.min(W/w,H/h)*zoom;
  const a=Math.cos(theta),b=Math.sin(theta),c=Math.cos(phi),d=Math.sin(phi);
  const [x,y,z]=pivot||[0,0,cameraZ];
  const fX=K[0][0]*s,fY=K[1][1]*s,skX=K[1][0]*s,skY=K[0][1]*s;
  const ox=W*(.5+dx)+(K[2][0]+.5-w*.5)*s,oy=H*(.5+dy)+(K[2][1]+.5-h*.5)*s;
  // Matrix rows for X, Y and Z after orbiting around the scene centre.
  const X=[a,0,b,-a*x-b*z],Y=[b*d,c,-d*a,-b*d*x-c*y+d*a*z],Z=[-b*c,d,a*c,z+b*c*x-d*y-a*c*z];
  const U=X.map((u,i)=>u*fX+Y[i]*skX),V=Y.map((v,i)=>v*fY+X[i]*skY);
  return {U,V,Z,ox,oy,s};
}
function render(){
  task=null;
  if(!visible||!view||(view.only?!instances:!parts.length))return;
  const v=view, {width:W,height:H} = v, area=W*H;
  if(!area)return;
  const preview=v.moving||(!v.only&&parts.length<16);
  const blocks=v.only?[instances]:(v.moving?[parts[0]]:parts);
  const {U,V,Z,ox,oy,s}=project(v);
  const [u0,u1,u2,u3]=U,[v0,v1,v2,v3]=V,[z0,z1,z2,z3]=Z;
  const depth=new Float32Array(area);depth.fill(Infinity);
  const index=new Int32Array(area);index.fill(-1);
  const hits=new Uint16Array(area),ink=new Uint16Array(area);
  const maxID=Math.max(1,...v.models.map(a=>a.id));
  const permitted=new Uint8Array(maxID+1),paints=new Uint8Array((maxID+1)*3);
  for(const m of v.models){permitted[m.id]=m.valid?1:2;paints.set(m.color,m.id*3)}
  const density=v.only?1:source.working[1]/source.shape[1]*(v.moving?4:4/Math.sqrt(blocks.length));
  const radius=Math.min(4,Math.floor((1.14*density*s+0.25)*.5));
  let matched=0;
  for(let t=0;t<blocks.length;t++){
    const {x,y,z,ids}=blocks[t];
    for(let i=0,n=z.length;i<n;i++){
      const pz=z[i];if(!(pz>0))continue;
      const owner=ids[i*2],inst=ids[i*2+1];
      const gid=inst||owner;
      if(v.single&&gid!==v.single)continue;
      if(v.only&&!permitted[gid])continue;
      matched++;
      const px=x[i],py=y[i],tz=z0*px+z1*py+z2*pz+z3;
      if(tz<=.001)continue;
      const sx=Math.floor(ox+(u0*px+u1*py+u2*pz+u3)/tz);
      const sy=Math.floor(oy+(v0*px+v1*py+v2*pz+v3)/tz);
      if(sx<0||sx>=W||sy<0||sy>=H)continue;
      const allowed=permitted[gid];
      const label=allowed&&(v.candidates||inst||(allowed===2&&(v.rejected||gid===v.active)))?gid:0;
      const pick=allowed&&(inst||v.candidates||(!v.review&&allowed===2)||label)?gid:0;
      const code=(i<<4)|t;
      if(radius===0){
        const k=sy*W+sx;
        if(tz<depth[k]){depth[k]=tz;index[k]=code;hits[k]=pick;ink[k]=label}
      }else{
        const left=Math.max(0,sx-radius),right=Math.min(W-1,sx+radius),bottom=Math.min(H-1,sy+radius);
        for(let yy=Math.max(0,sy-radius);yy<=bottom;yy++){
          for(let k=yy*W+left;k<=yy*W+right;k++){
            if(tz<depth[k]){depth[k]=tz;index[k]=code;hits[k]=pick;ink[k]=label}
          }
        }
      }
    }
  }
  const pixels=new Uint8ClampedArray(area*4);
  const counts=new Float64Array(maxID+1),xs=new Float64Array(counts.length),ys=new Float64Array(counts.length);
  const selected=v.active,raw=v.raw;
  for(let i=0,j=0;i<area;i++,j+=4){
    pixels[j+3]=255;
    const code=index[i];
    if(code<0){pixels[j]=22;pixels[j+1]=25;pixels[j+2]=28;continue}
    const ch=blocks[code&15].rgba,p=(code>>>4)*4;
    const r=ch[p],g=ch[p+1],b=ch[p+2],id=ink[i];
    if(id){counts[id]++;xs[id]+=i%W;ys[id]+=Math.floor(i/W)}
    if(raw||!id){
      const mul=raw||!v.models.length?1:.65;
      pixels[j]=r*mul;pixels[j+1]=g*mul;pixels[j+2]=b*mul;
    }else{
      const l=.5+(r+g+b)/900,alpha=permitted[id]===2?.48:(id===selected?.86:.74);
      const m=alpha*l,k=3*id;
      pixels[j]=paints[k]*m+r*(1-alpha);pixels[j+1]=paints[k+1]*m+g*(1-alpha);pixels[j+2]=paints[k+2]*m+b*(1-alpha);
    }
  }
  // Mark only visible boundaries. A rejected region never paints a line
  // across a nearer point. Anchor labels to a visible pixel of the same ID.
  // A one-device-pixel tint preserves the measured points and the hit buffer.
  // Use less ink on sparse samples so pinholes do not turn into white patches.
  const nearest=new Float64Array(counts.length);nearest.fill(Infinity);
  const anchors=[];
  for(let id=1;id<counts.length;id++)if(counts[id]){xs[id]/=counts[id];ys[id]/=counts[id]}
  for(let i=0;i<area;i++){
    const id=ink[i];if(!id)continue;
    const u=i%W,y=Math.floor(i/W);
    const dist=(u-xs[id])**2+(y-ys[id])**2;
    if(dist<nearest[id]){nearest[id]=dist;anchors[id]=[u,y]}
    if(raw||u<1||u>=W-1||y<1||y>=H-1)continue;
    const n=Number(ink[i-1]!==id)+Number(ink[i+1]!==id)+Number(ink[i-W]!==id)+Number(ink[i+W]!==id);
    if(!n||n>2)continue;
    if(id!==selected&&permitted[id]===2&&((u+y)%10)<5)continue;
    const j=i*4,k=3*id;
    const alpha=(id===selected?.90:.64)*(n===1?.88:1);
    for(let c=0;c<3;c++){
      const line=id===selected?255:paints[k+c]*1.1;
      pixels[j+c]+=alpha*(line-pixels[j+c]);
    }
  }
  function projectPoint(p){
    const [x,y,z]=p,zz=(z0*x+z1*y+z2*z)*.001+z3;
    const u=Math.floor(ox+((u0*x+u1*y+u2*z)*.001+u3)/zz),y2=Math.floor(oy+((v0*x+v1*y+v2*z)*.001+v3)/zz);
    if(zz<=0||u<0||u>=W||y2<0||y2>=H)return null;
    return [u,y2,zz];
  }
  function projectMM(p){
    const q=projectPoint(p);
    return q&&depth[q[1]*W+q[0]]>=q[2]-.035?q.slice(0,2):null;
  }
  const badges=[];
  for(const m of v.models){
    if(!anchors[m.id]||counts[m.id]<30*v.ratio*v.ratio)continue;
    const anchor=anchors[m.id];
    badges.push({id:m.id,anchor,refs:m.refs?.map(projectMM),axes:m.axes?.map(projectMM)});
  }
  last={seq:v.seq,hits,index,blocks};
  postMessage({type:'render',seq:v.seq,width:W,height:H,pixels:pixels.buffer,badges,matched,
    focused:counts[selected]||0,preview},[pixels.buffer]);
}
function schedule(){
  if(!task&&visible)task=setTimeout(render,0);
}
onmessage=({data:d})=>{
  if(d.type==='source'){source=d;cameraZ=d.centerZ;return}
  if(d.type==='pause'){visible=false;return}
  if(d.type==='view'){
    view=d;visible=true;
    if(view.only)loadInstances();else load();
    schedule();return;
  }
  if(d.type==='retry'){failure='';progress();if(view.only)loadInstances();else load();return}
  if(d.type==='pick'&&last&&last.seq===d.seq){
    const code=last.index[d.k];
    if(code==null||code<0)return;
    const a=last.blocks[code&15],i=code>>>4;
    send({type:'pick',seq:d.seq,id:last.hits[d.k],xyz:[a.x[i],a.y[i],a.z[i]].map(n=>n*1000)});
  }
};

