'use strict';
const tones=['#37d49a','#ffc34a','#ff8070'];
const coords=paths=>paths.filter(v=>v.length).map(v=>'M'+v.map(p=>p.join(',')).join('L')+'Z').join('');
function shape(paths,col,alpha=.06,extra='',width=1){
 return '<path d="'+coords(paths)+'" stroke="'+col+'" stroke-width="'+width+'" stroke-linejoin="round" vector-effect="non-scaling-stroke" fill="'+col+'" fill-opacity="'+alpha+'" fill-rule="evenodd" '+extra+'/>'
}
function seg(a,b,color,width=2){
 return '<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+color+'" stroke-width="'+width+'" vector-effect="non-scaling-stroke" pointer-events="none"/>'
}
function dot(p,r,color,stroke='none'){
 return '<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+color+'" stroke="'+stroke+'" stroke-width="1.6" pointer-events="none"/>'
}

function fitBadge(a,p,w,h,used,sel=false,scale=1){
  if(!p)return '';
  const bw=(id(a).length>2?106:87)*scale,bh=48*scale;
  let x,y;
  for(let k=0;k<120;k++){
    const r=28*Math.sqrt(k)*scale;
    x=Math.max(bw/2+3,Math.min(w-bw/2-3,p[0]+r*Math.cos(k*2.4)));
    y=Math.max(bh/2+3,Math.min(h-bh/2-3,p[1]+r*Math.sin(k*2.4)));
    if(used.every(([u,v])=>Math.abs(u-x)>bw+5||Math.abs(v-y)>bh+5))break;
  }
  used.push([x,y]);
  const tail=Math.hypot(x-p[0],y-p[1])>32*scale?seg(p,[x,y],'white',1)+dot(p,4*scale,'white'):'';
  return tail+'<g data-mask="'+id(a)+'" transform="translate('+x+' '+y+') scale('+scale+')">'+
    '<rect x="'+(-bw/scale/2)+'" y="-24" width="'+bw/scale+'" height="48" rx="14" fill="'+(sel?'#fff':'#141414')+'" fill-opacity=".94" stroke="'+(sel?'#111':'#fff')+'" stroke-width="2"/>'+
    '<circle cx="'+(-bw/scale/2+16)+'" cy="0" r="7.5" fill="'+(tones[a.state]||'#d1d1d1')+'"/>'+
    '<text x="10" y="11" font-family="Arial,sans-serif" font-size="31" font-weight="bold" fill="'+(sel?'#111':'white')+'" text-anchor="middle">'+id(a)+'</text></g>';
}
// The dot stays on the measured centre. Place its letter inside the box,
// keeping both the raw edge and the exact centre easy to check.
function referenceOffset(p,center,distance){
  const dx=center[0]-p[0],dy=center[1]-p[1],length=Math.hypot(dx,dy);
  return length ? [dx*distance/length,dy*distance/length] : [distance,0];
}
function referenceMark(p,i,scale,center){
  const [x,y]=referenceOffset(p,center,26);
  return '<g transform="translate('+p[0]+' '+p[1]+') scale('+scale+')" pointer-events="none">'+
    '<circle r="6.5" fill="#df3734" stroke="white" stroke-width="1.8"/>'+
    '<text x="'+x+'" y="'+(y+9)+'" text-anchor="middle" font-family="Arial" font-size="26" font-weight="bold" stroke="#272727" stroke-width="4" stroke-linejoin="round" paint-order="stroke" fill="white">'+['A','B'][i]+'</text></g>';
}
function geometry(q,refs,ok,selected=true,scale=1){
  if(!q||!ok)return '';
  const center=[0,1].map(k=>q.reduce((sum,v)=>sum+v[k],0)/q.length);
  return refs.map((p,i)=>seg(q[i*2],q[i*2+1],'#277bff',selected?1.35:.95)+
    (selected?referenceMark(p,i,scale,center):dot(p,5*scale,'#ff5249','white'))).join('');
}
// Use the audited projection in the RGB plane and the same rotation as replay.project_cloud.
function axes(g,cloud,audit,scale){
  const {x,y,z}=g.pose_6d,center=[x,y,z];
  const K=detail.audit.projection.ray_to_working_pixel;
  function rgb([X,Y,Z]){
    return [0,1].map(k=>X/Z*K[0][k]+Y/Z*K[1][k]+K[2][k]);
  }
  function cloudPlane(p){
    const yaw=-16*Math.PI/180,pitch=17*Math.PI/180;
    const u=p[0]*Math.cos(yaw)-p[2]*Math.sin(yaw);
    const rotatedZ=p[0]*Math.sin(yaw)+p[2]*Math.cos(yaw);
    return [u,p[1]*Math.cos(pitch)+rotatedZ*Math.sin(pitch)];
  }
  let project=rgb;
  if(cloud){
    const corners=g.body_corners_3d_mm.map(cloudPlane),q=audit.cloud_quad;
    const length=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
    const ratio=length(q[0],q[2])/length(corners[0],corners[2]);
    project=p=>cloudPlane(p).map((n,i)=>q[0][i]+(n-corners[0][i])*ratio);
  }
  const origin=project(center);
  return ['#ff625d','#30ec8f','#60acff'].map((color,i)=>{
    const end=project(center.map((v,j)=>v+g.rotation_matrix[j][i]*108));
    return seg(origin,end,color,1.5)+dot(end,3.8*scale,color)+
      '<text x="'+(end[0]+6*scale)+'" y="'+(end[1]-5*scale)+'" font-size="'+(26*scale)+'" stroke="#181818" stroke-width="4" paint-order="stroke" fill="'+color+'" font-weight="bold" pointer-events="none">'+'XYZ'[i]+'</text>';
  }).join('');
}
function cameraCrop(paths,w,h){
  const pts=paths.flat();
  if(!isolated||!pts.length)return [0,0,1];
  const extents=[0,1].map(k=>{
    const values=pts.map(p=>p[k]);
    return [Math.min(...values),Math.max(...values)];
  });
  const [x,y]=extents;
  const zoom=Math.max(1,Math.min(5,w/(x[1]-x[0])/1.35,h/(y[1]-y[0])/1.35));
  const start=(range,size)=>Math.min(size-size/zoom,Math.max(0,(range[0]+range[1]-size/zoom)/2));
  return [start(x,w),start(y,h),zoom];
}
function paneMarks(right){
  const [h,w]=detail.result.registration.working_shape;
  const svg=$(right?'pointOverlay':'overlay'),img=$(right?'cloud':'rgb');
  const cloud=right&&step>=3;
  if(right) img.parentElement.classList.toggle('missing',Boolean(isolated&&cloud&&!detail.audit.boxes[focus.instance_id].cloud));
  const src=link(right?(cloud?'cloud.jpg':'depth.jpg'):'rgb.jpg');
  if(img.getAttribute('src')!==src){
    const screen=img.parentElement;
    screen.classList.remove('unavailable');
    screen.classList.add('loading');
    img.onload=()=>screen.classList.remove('loading');
    img.onerror=()=>{screen.classList.remove('loading');screen.classList.add('unavailable')};
    img.src=src;
  }
  svg.setAttribute('viewBox','0 0 '+w+' '+h);
  img.parentElement.style.aspectRatio=w+' / '+h;
  const list=isolated?[focus]:filteredRecords();
  const boxPaths=a=>{
    const b=detail.audit.boxes[a.instance_id];
    if(step>=3&&a.g.valid_pose_6d)return [cloud?b.cloud_quad:a.g.body_corners];
    return cloud?b.cloud_paths||[]:a.paths;
  };
  const [x,y,zoom]=cameraCrop(focus?boxPaths(focus):[],w,h);
  const scale=w/1440/zoom;
  img.style.transformOrigin='0 0';
  img.style.transform='scale('+zoom+') translate('+(-100*x/w)+'%,'+(-100*y/h)+'%)';
  if(step===0){svg.replaceChildren();return}
  if(step===1){
    svg.innerHTML=detail.trace.slice().reverse().map(t=>shape(t.paths,t.decision?'#ddd':'#41efb3',.07,'data-raw="'+t.instance_id+'"',.9)).join('');
    return;
  }
  let base='',badges='';
  const used=[];
  const sorted=list.slice().sort((a,b)=>Number(a===focus)-Number(b===focus));
  for(const a of sorted){
    const b=detail.audit.boxes[a.instance_id],g=a.g,sel=focus===a;
    if(cloud&&!b.cloud)continue;
    const paths=boxPaths(a);
    const color=step===2?'#5df2ce':tones[a.state];
    const attr='data-mask="'+id(a)+'"'+(step>=3&&!g.valid_pose_6d?' stroke-dasharray="4 4"':'');
    if(sel)base+=shape(paths,'#161616',0,attr+' stroke-opacity=".28"',2);
    base+=shape(paths,sel?'white':color,sel ? .13 : step===2 ? .08 : .018,attr,sel?1.2:.85);
    if(step===3&&sel&&g.valid_pose_6d)base+=axes(g,cloud,b,scale);
    if(step===4&&g.valid_grasp_reference){
      const refs=cloud?b.cloud_refs:g.grasp_references.map(ref=>ref.pixel);
      base+=geometry(paths[0],refs,true,sel,scale);
    }
  }
  for(const a of sorted.reverse()){
    const b=detail.audit.boxes[a.instance_id];
    let p=cloud?b.cloud:b.rgb;
    if(!p)continue;
    if(step===3&&a===focus&&a.g.valid_pose_6d)p=boxPaths(a)[0][0];
    badges+=fitBadge(step===2?{...a,state:null}:a,[(p[0]-x)*zoom,(p[1]-y)*zoom],w,h,used,a===focus,w/1440);
  }
  svg.innerHTML='<g transform="scale('+zoom+') translate('+(-x)+' '+(-y)+')">'+base+'</g>'+badges;
}
function draw(){
  const counts=[null,current.raw,current.selected,current.poses,current.refs];
  const symbols=['image','layers','boxes','cube','target'];
  $('flow').innerHTML=titles.map((title,i)=>
    '<button data-step="'+i+'" aria-pressed="'+(step===i)+'">'+icon(symbols[i],17)+(i===1&&syntheticDemo()?'预置掩膜':title)+
    (counts[i]!=null?'<span class="amount">'+counts[i]+'</span>':'')+'</button>').join(icon('next',14));
  const nav=$('flow'),active=nav.querySelector('[aria-pressed=true]');
  const navBox=nav.getBoundingClientRect(),tabBox=active.getBoundingClientRect();
  if(tabBox.right>navBox.right)nav.scrollLeft+=tabBox.right-navBox.right;
  if(tabBox.left<navBox.left)nav.scrollLeft+=tabBox.left-navBox.left;
  $('rgbTitle').textContent=['RGB 原图',syntheticDemo()?'预置掩膜':'SAM3 掩膜','RGB 候选','RGB 位姿','RGB 分割'][step];
  $('cloudTitle').textContent=['点云深度','深度与掩膜','深度与候选','点云位姿','点云分割'][step];
  $('orbit').style.aspectRatio=detail.result.registration.working_shape.slice().reverse().join(' / ');
  $('isolate').disabled=step<2||!focus;
  $('isolate').setAttribute('aria-pressed',String(isolated));
  $('orbitBtn').disabled=!detail;
  $('orbitBtn').title='整帧原始点云 · 叠加分割 · 拖动旋转，滚轮缩放，点击选择';
  paneMarks(false);
  paneMarks(true);
  cloudView.sync();
  $('rgbDownload').title='下载当前 RGB 叠加图';
  const hint=cloudView.active()?'拖动旋转 · 滚轮缩放 · Shift 拖动平移 · 点击查 XYZ':step>=3&&focus&&!detail.audit.boxes[focus.instance_id].cloud?'#'+id(focus)+' 无可投影的深度点':step===0?'深度图中黄近紫远，黑色为缺测':step===1?'绿色为保留掩膜，灰色为消歧时移除的掩膜':step===2?'双视图显示消歧后的候选区域':step===3&&focus?.g.valid_pose_6d?'所选木箱的局部坐标轴为 X、Y、Z':focus?.g.valid_grasp_reference?'A / B 为宽边中心参考点':'';
  const legend=step<3?'':labels.map((s,i)=>'<span><i style="background:'+tones[i]+'"></i>'+s+'</span>').join('');
  $('legend').innerHTML=legend+(hint?'<span class="hint">'+hint+'</span>':'');
}
async function saveImage(cloud){
 const source=$(cloud?'cloud':'rgb'),svg=$(cloud?'pointOverlay':'overlay').cloneNode(true),[h,w]=detail.result.registration.working_shape;
 const name=current.key+(cloud?'_cloud':'_rgb')+'.png';
 svg.setAttribute('xmlns','http://www.w3.org/2000/svg');svg.setAttribute('width',w);svg.setAttribute('height',h);
 const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
 const ctx=canvas.getContext('2d'),img=new Image();
 const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'}));
 try{
  const ticket=seq,view=step,selection=focus,crop=isolated;
  await source.decode();
  if(ticket!==seq||view!==step||selection!==focus||crop!==isolated)return message('画面已切换，请重新导出');
  const m=new DOMMatrix(getComputedStyle(source).transform);
  ctx.setTransform(m.a,0,0,m.d,m.e*w/source.clientWidth,m.f*h/source.clientHeight);
  ctx.drawImage(source,0,0,w,h);ctx.resetTransform();
  img.src=url;await img.decode();ctx.drawImage(img,0,0);
  const a=document.createElement('a');a.download=name;a.href=canvas.toDataURL();a.click()
 }catch(e){message('未能导出图片，请待加载完成后重试')}finally{URL.revokeObjectURL(url)}
}
$('rgbDownload').href='#';$('rgbDownload').onclick=e=>{e.preventDefault();saveImage(false)};

