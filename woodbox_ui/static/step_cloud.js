'use strict';
// Highlight only edges actually flagged by the measured continuation test.
// In orbit the endpoints are projected with the same camera as the board.
function guardMarks(guard,q){
  if(!guard||!q?.every(Boolean))return '';
  return guard.outside_counts.map((n,i)=>{
    if(n<guard.outside_min)return '';
    const a=q[i],b=q[(i+1)%4];
    const [x,y]=a.map((v,j)=>(v+b[j])*.5);
    return seg(a,b,'#ff5147',2.5)+'<text x="'+x+'" y="'+y+'" text-anchor="middle" font-size="24" font-weight="600" fill="#fff" stroke="#89231c" stroke-width="4" paint-order="stroke">'+guardEdges[i]+' · '+n+'/'+guard.samples+'</text>';
  }).join('');
}
function boundaryMarks(d,q,fields){
  if(!d||!q?.every(Boolean))return '';
  const flags=fields.map(field=>boundaryRows(d,field));
  const blocked=guardEdges.map((_,i)=>i).filter(i=>flags.some(rows=>rows[i]?.pass===false));
  return markBlockedSides(q,blocked,fields.includes('occlusion')?'#ffbb39':'#ff5147');
}
function markBlockedSides(q,blocked,col='#ffbb39'){
  if(!q?.every(Boolean)||!blocked?.length)return '';
  return q.map((a,i)=>{
    if(!blocked.includes(i))return '';
    const other=q[(i+1)%4],mid=a.map((x,j)=>(x+other[j])/2);
    return seg(a,other,col,2.5)+'<text x="'+mid[0]+'" y="'+mid[1]+'" font-size="24" text-anchor="middle" fill="#fff" stroke="#222" stroke-width="4" paint-order="stroke">'+guardEdges[i]+'</text>';
  }).join('');
}
// The stored endpoints bound just the longest missing run, in working pixels.
function depthMarks(d,run,convert=p=>p){
  if(!d||!(d.max_edge_run_fraction>=d.limits?.max_edge_run_fraction)||
     run?.length!==2||!run.every(Boolean))return '';
  const [a,b]=run.map(p=>convert(p));
  return a&&b?seg(a,b,'#ff5147',4):'';
}
// V56 and older archives used a fixed tolerance for the plane preview.
function planeGate(b){
  return Number.isFinite(b?.plane_gate_mm)&&b.plane_gate_mm>0?b.plane_gate_mm:3.5;
}
function planeSampleLegend(b){
  const marks=[];
  if(b?.samples?.length)marks.push('白点为内部采样');
  if(b?.edge_samples?.length)marks.push('蓝点为边缘采样');
  return marks.length?marks.join('，')+'。':'';
}
const stepCloud=(()=>{
  const panel=$('visual'),canvas=$('stepXYZ'),ctx=canvas.getContext('2d',{alpha:false});
  const marks=$('marks'),image=$('diagram'),note=$('figureNote'),status=$('stepStatus');
  const orig=()=>({yaw:0,pitch:0,dx:0,dy:0,zoom:1});
  const color='#36edb2', amber='#ffbb39',red='#ff705a';
  const count=x=>x.toLocaleString('zh-CN');
  const hint='拖动旋转 · 滚轮缩放 · Shift 拖动平移 · 点选查 XYZ · 双击复位';
  let spec,worker,preferred='cloud',camera=orig(),seq=0,stepNo=0,painted=-1,drag,failed=false;
  const dots=$('showStepCloud'),rgb=$('showStepRGB');
  const captions=[
    '黑色区域没有有效点云。',
    '青色为所选掩膜。',
    '青色表示保留，红色表示移除。',
    '蓝色为所选区域的有效点。',
    '',
    '青色为候选点，黄色虚线为估计的初始框。',
    '初始框为白色虚线。截面支撑点为绿色，未通过的采样位置为红色。',
    '青色为板面点，红色为未通过检查的点。',
    '青色为当前箱面，橙色为邻箱高差，红色为遮挡。',
    '坐标轴表示箱面位姿，只有通过复核才标记 A、B 两个参考点。',
    '彩色为导出的木箱点云，灰色为背景。'
  ];
  function caption(home){
    const {k,b,g,recovery}=spec;
    let s=captions[k];
    if(k===2&&recovery){
      s='青色为'+recovery.retained+'内的实测点。'+(home?'黄色虚线标记'+recovery.outline+'。':'');
    }
    if(spec.direct||((k===6||k===7||k===9)&&(b?.boundary||g?.boundary)))s=spec.rgbNote;
    if(k===4){
      s=b?.normal?'青色点距平面 ≤ '+planeMM(planeGate(b))+' mm，黄色点超出该范围。':'未能确定平面。青色为候选点。';
      if(home)s+=planeSampleLegend(b);
    }
    if(k===8&&g?.occlusion_review?.kind==='separated_projection')s='黄色为仅保留位姿的箱面，红色为保留的遮挡。单帧无法确认接触或受力。';
    if(k===7&&!(b?.boundary||g?.boundary)&&b?.board_guard?.outside_counts.some(n=>n>=b.board_guard.outside_min))
      s+=' 红线标出框外仍有连续板面的边，数字为延伸截面数与采样总数。';
    if(k===7&&!b?.boundary&&b?.fit_disagreement)s+=' 橙色虚线为存在冲突的复查框。';
    if(k===9&&g?.failure_reason==='projection_reference_withheld')s='该箱仍存在投影视角遮挡，只显示位姿。请返回第 9 步复核。';
    if(!home&&k>=5)s+=k===5&&detail.result.version>=56?' 截面投影在箱面平面上。':' 线框投影来自拟合平面，不代表补测的点。';
    return s;
  }
  function offset4(v,p){return p[0]*v[0]+p[1]*v[1]+p[2]*v[2]+v[3]}
  // Pixel-space labels remain in the native camera view only. In orbit,
  // lift model geometry onto its own fit plane before projecting it again.
  function rotated(C){
    const {k,b,g}=spec;
    if(k<5)return '';
    const K=detail.audit.projection.ray_to_working_pixel;
    const det=K[0][0]*K[1][1]-K[0][1]*K[1][0];
    const project=p=>{
      const z=offset4(C.c,p);
      return z>1?[C.dx+offset4(C.u,p)/z,C.dy+offset4(C.t,p)/z]:null;
    };
    function lift(pair,fit=b){
      if(!fit?.normal||!pair)return null;
      const a=pair[0]-K[2][0],d=pair[1]-K[2][1];
      const x=(a*K[1][1]-d*K[1][0])/det,y=(d*K[0][0]-a*K[0][1])/det;
      const n=fit.normal,z=-fit.offset/(x*n[0]+y*n[1]+n[2]);
      return z>0?project([x*z,y*z,z]):null;
    }
    function wire(q,col,fit=b,dash=false){
      if(!q)return '';
      const p=q.map(pair=>lift(pair,fit));
      return p.every(Boolean)?shape([p],col,0,dash?'stroke-dasharray="6 4"':'',1):'';
    }
    if(spec.direct)return templateFit.draw(k,b,lift);
    let html='';
    const rim=b.boundary||g?.boundary;
    const registration=g?.registration_fit||b?.registration_fit;
    if(k===6&&registration){
      if(registration.decision==='applied')html+=wire(registration.before_quad,amber,b,true);
    }else if(k<=6)html+=wire(k===6&&rim?.coarse_quad||b.initial,k===5?amber:'#fff',b,true);
    if(k===6&&!rim)for(const e of b.scan||[])e.samples.forEach((s,j)=>{
      const p=lift(s);if(p)html+=dot(p,3.7,e.support[j]?color:red);
    });
    if(k===7){
      html+=wire(b.fit_disagreement?.alternate_quad,amber,b,true);
      b.grid_xy?.forEach((line,i)=>line.forEach((s,j)=>{
        const p=lift(s);if(p)html+=dot(p,4,['#a7afb9',red,color][b.grid[i][j]]);
      }));
    }
    if(k===8)for(const [name,peer] of Object.entries(detail.audit.boxes)){
      if(peer.overlap&&name!==g.instance_id)html+=wire(peer.quad,'#ddd',peer);
    }
    if(k>=6&&k<9)html+=wire((k===7&&b.depth_quad)||b.quad,k===7?'#fff':g.occlusion_review?.kind==='separated_projection'?amber:color);
    if(k===6&&registration)html+=contourFit.samples(b,lift);
    if(k===7&&b.board_guard)html+=guardMarks(b.board_guard,b.quad.map(p=>lift(p)));
    if(k===7&&rim)html+=boundaryMarks(rim,b.quad.map(p=>lift(p)),['drop','support']);
    if(k===7)html+=depthMarks(b.depth_check||g.depth_check,b.depth_run,lift);
    if(k===8){
      const names=new Set([g.instance_id,...(b.occlusion_review?.regions||[]).map(r=>r.neighbor)]);
      for(const name of names){
        const p=detail.audit.boxes[name];
        if(!p?.quad)continue;
        const pos=lift([0,1].map(j=>p.quad.reduce((a,t)=>a+t[j],0)/4),p);
        if(pos)html+='<text x="'+pos[0]+'" y="'+pos[1]+'" fill="white" text-anchor="middle" font-size="'+(canvas.width/48)+'" stroke="#1a2025" stroke-width="5" paint-order="stroke">#'+esc(name.slice(4))+'</text>';
      }
    }
    if(k>=9){
      const corners=g.body_corners_3d_mm.map(project);
      if(corners.every(Boolean)){
        const refs=g.grasp_references.map(t=>project(t.camera_mm));
        html+=shape([corners],k===10?'#fff':g.valid_grasp_reference?color:amber,0);
        if(g.valid_grasp_reference&&refs.every(Boolean))html+=geometry(corners,refs,true);
        if(k===9&&g.failure_reason==='rim_occlusion')html+=boundaryMarks(rim,corners,['occlusion']);
        if(k===9&&g.failure_reason==='template_reference_drop'){
          const depth=templateDepthEvidence(g.reference_depth||b.reference_depth);
          html+=markBlockedSides(corners,depth.blocked,'#ff5147');
        }
        if(k===9&&g.failure_reason==='rim_reference_unconfirmed')html+=markBlockedSides(corners,referenceEvidence(rim)?.blocked);
      }
      if(k===9){
        const P=g.pose_6d,center=[P.x,P.y,P.z],start=project(center);
        ['#ff625d','#30ec8f','#60acff'].forEach((col,i)=>{
          const end=project(center.map((v,j)=>v+g.rotation_matrix[j][i]*108));
          if(!start||!end)return;
          html+=seg(start,end,col,1.4)+'<text x="'+(end[0]+6)+'" y="'+(end[1]-6)+'" fill="'+col+'" font-size="24" font-weight="700" stroke="#222" stroke-width="4" paint-order="stroke">'+'XYZ'[i]+'</text>';
        });
      }
    }
    return html;
  }
  function render(){
    if(!worker||failed||preferred!=='cloud')return;
    panel.dataset.ready='false';
    worker.postMessage({type:'view',seq:++seq,...camera});
  }
  function error(){
    failed=true;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    status.textContent='实测点云载入失败，请重试或切换 RGB';
    $('stepRetry').hidden=false;panel.dataset.ready='false';marks.replaceChildren();
  }
  function receive({data:m}){
    if(m.error){error();return}
    if(preferred!=='cloud'||!spec||m.seq!==seq)return;
    if('pick' in m){
      status.textContent=m.pick?'相机 XYZ　'+m.pick.map(v=>v.toFixed(1)).join(' / ')+' mm':'此处无实测点';
      return;
    }
    if(m.stamp!==stepNo)return;
    painted=m.seq;
    ctx.putImageData(new ImageData(new Uint8ClampedArray(m.pixels),canvas.width,canvas.height),0,0);
    marks.innerHTML=m.home?spec.cloudMarks:rotated(m.C);
    note.textContent=caption(m.home);
    status.textContent=spec.k===0?'有效 XYZ　'+count(m.valid)+' 点':
      (spec.k===10?'本箱导出':spec.k<=2?'轮廓内':'掩膜内')+'　'+count(m.selected)+' 点';
    panel.dataset.ready='true';
  }
  function show(){
    const {k,b,g,overlay,a,t}=spec;
    const active=preferred==='cloud';
    dots.setAttribute('aria-pressed',String(active));
    rgb.setAttribute('aria-pressed',String(!active));
    panel.classList.toggle('stage3d',active);
    $('stepTilt').hidden=$('stepHome').hidden=$('stepHelp').hidden=!active;
    image.hidden=active;canvas.hidden=status.hidden=!active;
    $('stepRetry').hidden=true;
    panel.dataset.ready='false';marks.replaceChildren();
    if(!active){
      image.src=link('rgb.jpg');marks.innerHTML=overlay;
      note.textContent=spec.rgbNote;
      panel.dataset.ready='true';return;
    }
    const [h,w]=detail.result.registration.working_shape;
    canvas.width=w;canvas.height=h;
    if(!worker||failed){
      worker?.terminate();failed=false;
      worker=new Worker('/static/step_cloud_worker.js?v=49');
      worker.onmessage=receive;worker.onerror=error;
      worker.postMessage({type:'source',url:'/api/step-cloud/'+batch.id+'/'+current.i,
        shape:[h,w],range:detail.audit.range_mm,K:detail.audit.projection.ray_to_working_pixel});
    }
    note.textContent=caption(true);
    status.textContent='载入实测点云…';
    const key=k<=2?t:a;
    worker.postMessage({type:'step',stamp:++stepNo,k,key:key?Number(id(key)):0,raw:k<=2?t?.paths:null,
      planeGate:planeGate(b),plane:b?.normal?[...b.normal,b.offset]:null,quad:b?.quad,removed:!!t?.decision,
      review:b?.occlusion_review||g?.occlusion_review,withheld:g?.failure_reason==='projection_reference_withheld',
      colors:Object.fromEntries(records.map(r=>[Number(id(r)),r.g?.color_rgb])),
      z:b?.depth_mm?.[1]||detail.audit.range_mm.reduce((x,y)=>(x+y)/2)});
    render();
  }
  function update(s){
    if(!spec||spec.a!==s.a||spec.t!==s.t)camera=orig();
    spec=s;
    show();
  }
  function close(){
    if(panel.closest('#zoom'))$('zoom').close();
    worker?.terminate();worker=null;spec=null;drag=null;camera=orig();preferred='cloud';seq++;
    panel.dataset.ready='false';
  }
  function home(){camera=orig();render()}
  rgb.onclick=()=>{preferred='rgb';show()};
  dots.onclick=()=>{preferred='cloud';show()};
  $('stepHome').onclick=home;
  $('contourToggle').onclick=()=>{
    const hidden=document.documentElement.classList.toggle('hideContourSamples');
    $('contourToggle').textContent=(hidden?'显示':'隐藏')+$('contourToggle').dataset.label;
  };
  $('stepTilt').onclick=()=>{camera={...orig(),yaw:-.38,pitch:.47};render()};
  $('stepRetry').onclick=show;
  $('stepHelp').textContent=hint;
  $('stepBigger').innerHTML=icon('zoom');
  $('stepBigger').onclick=()=>{
    if(preferred==='rgb')return zoom('visual');
    panel.dataset.source='cloud-evidence';
    panel.style.setProperty('--ratio',canvas.width/canvas.height);
    $('zoomContent').replaceChildren(panel);$('zoom').showModal();
  };
  $('zoom').addEventListener('close',()=>{
    if(panel.closest('#zoom')){$('stepSlot').append(panel);delete panel.dataset.source}
  });
  panel.onclick=e=>{
    e.stopPropagation();
    if(preferred==='rgb')zoom('visual');
  };
  panel.ondblclick=()=>{if(preferred==='cloud')home()};
  panel.onpointerdown=e=>{
    if(preferred!=='cloud'||e.target.tagName==='BUTTON'||e.button!==0)return;
    panel.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,cam:{...camera},pan:e.shiftKey,moved:false};
  };
  panel.onpointermove=e=>{
    if(!drag)return;
    const x=e.clientX-drag.x,y=e.clientY-drag.y;
    if(!drag.moved&&Math.hypot(x,y)<3)return;
    drag.moved=true;
    if(drag.pan){
      camera.dx=drag.cam.dx+x/panel.clientWidth;camera.dy=drag.cam.dy+y/panel.clientHeight;
    }else{
      camera.yaw=drag.cam.yaw+4*x/panel.clientWidth;
      camera.pitch=Math.max(-1.48,Math.min(1.48,drag.cam.pitch-4*y/panel.clientHeight));
    }
    render();
  };
  panel.onpointercancel=()=>{drag=null};
  panel.onpointerup=e=>{
    if(drag&&!drag.moved&&worker){
      const rect=panel.getBoundingClientRect();
      const x=Math.floor((e.clientX-rect.left)*canvas.width/rect.width);
      const y=Math.floor((e.clientY-rect.top)*canvas.height/rect.height);
      worker.postMessage({type:'pick',seq:painted,i:x+y*canvas.width});
    }
    drag=null;
  };
  panel.addEventListener('wheel',e=>{
    if(preferred!=='cloud')return;
    e.preventDefault();
    const rect=panel.getBoundingClientRect(),x=(e.clientX-rect.left)/rect.width-.5,y=(e.clientY-rect.top)/rect.height-.5;
    const zoom=Math.max(.65,Math.min(6,camera.zoom*Math.exp(-.001*e.deltaY)));
    camera.dx=x-(x-camera.dx)*zoom/camera.zoom;camera.dy=y-(y-camera.dy)*zoom/camera.zoom;
    camera.zoom=zoom;render();
  },{passive:false});
  return {update,close};
})();

