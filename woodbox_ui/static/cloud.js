'use strict';
// One shared renderer for the workbench, enlarged view, and human review.
// The worker retains data for the current frame only and picks from the depth buffer.
const cloudView=(()=>{
  const panel=$('orbit'),canvas=$('scene'),ctx=canvas.getContext('2d',{alpha:false});
  const info=$('cloudInfo'),button=$('orbitBtn'),modes=[...panel.querySelectorAll('[data-cloud-mode]')];
  const voteColors={correct:[53,218,154],false_positive:[255,106,91],uncertain:[255,190,59]};
  const initial=()=>({theta:0,phi:0,zoom:1,dx:0,dy:0,pivot:null});
  const counter=n=>n.toLocaleString('zh-CN');
  let enabled=new URLSearchParams(location.search).get('cloud')==='1';
  let viewer=null,scope=null,mode='full',camera=initial(),drag,seqNo=0,painted=-1,stamps=[];
  let scheduled=false,settler,moving=false,prog={},stats=null,pickText='',pickTimeout,groupKey='',lastReview,reviewing=false;
  let nativeRatio=1,hiddenError='';
  function clearImage(){
    ctx.fillStyle='#16191c';ctx.fillRect(0,0,canvas.width,canvas.height);
    painted=-1;stamps=[];stats=null;
  }
  function isSingle(){return !scope&&isolated&&focus}
  function selected(){return scope?scope.active:focus?.instance_id}
  function goHome(){
    camera=initial();
    if(isSingle()){
      const p=focus.g.pose_6d,b=detail.audit.boxes[focus.instance_id];
      const [h,w]=detail.result.registration.working_shape;
      const K=detail.audit.projection.ray_to_working_pixel;
      if(p)camera.pivot=[p.x/1000,p.y/1000,p.z/1000];
      else if(b.rgb&&b.depth_mm){
        const z=b.depth_mm[1]/1000;
        camera.pivot=[(b.rgb[0]-K[2][0])*z/K[0][0],(b.rgb[1]-K[2][1])*z/K[1][1],z];
      }
      if(camera.pivot){
        const [x,y,r,t]=focus.bounds;
        camera.zoom=Math.min(5,.75*Math.min(w/(r-x),h/(t-y)));
      }
    }
    moving=false;clearTimeout(settler);
    pickText='';queue();
  }
  function status(){
    const only=mode==='only',failed=only?hiddenError:prog.failed;
    const done=only?prog.instanceCount!=null:prog.received===16;
    const working=stats&&(stats.preview||moving);
    const ready=done&&stats&&!working&&!failed&&painted===seqNo&&!scheduled;
    const dots=only?prog.instanceCount:prog.loaded;
    const name=only?'实例':isSingle()?'聚焦':'整帧';
    const count=isSingle()&&stats?stats.matched:dots;
    panel.dataset.ready=ready?'true':'false';
    panel.dataset.loaded=String(dots||0);
    $('sceneRetry').hidden=!failed;
    $('cloudSave').disabled=!ready;
    if(failed)info.textContent=failed;
    else if(!done)info.textContent=only?'读取实例点云…':prog.received?'预览 · 已载入 '+prog.received+'/16 片 · '+counter(prog.loaded)+' 点':'正在读取整帧点云…';
    else if(!stats)info.textContent='正在绘制…';
    else if(working)info.textContent='交互预览 · 松开后显示全部有效点';
    else if(!count||(only&&!stats.matched))info.textContent=only?'本帧没有符合筛选条件的实例':isSingle()?'所选候选没有有效深度点':'本帧没有有效深度点';
    else if(pickText)info.textContent=pickText;
    else {
      const f=records.find(r=>r.instance_id===selected());
      const miss=f&&!scope&&mode!=='only'&&!detail.audit.boxes[f.instance_id].known;
      info.textContent=name+' · '+counter(count)+' 点'+(miss?' · #'+id(f)+' 无有效深度':'');
    }
  }
  function applyMode(next){
    if(next==='only'&&(!current?.poses||(!scope&&!focus?.g.valid_pose_6d)))next='full';
    const changed=mode!==next;mode=next;
    for(const m of modes){
      m.setAttribute('aria-pressed',String(m.dataset.cloudMode===mode));
      m.disabled=m.dataset.cloudMode==='only'&&(!current?.poses||(!scope&&!focus?.g.valid_pose_6d));
    }
    $('showRejected3d').parentElement.hidden=!!scope||mode!=='full'||step===2;
    if(changed){clearImage();pickText='';hiddenError=''}
  }
  function models(){
    const set=scope?records:filteredRecords();
    return set.filter(r=>!isSingle()||r===focus).map(a=>{
      const g=a.g,key=Number(id(a)),active=a.instance_id===selected();
      const color=scope&&voteColors[scope.choices[a.instance_id]]||
        (g.valid_pose_6d?g.color_rgb:(!scope&&step===2?[53,204,176]:[253,122,98]));
      const row={id:key,color,valid:g.valid_pose_6d};
      if(!scope&&step===4&&g.valid_grasp_reference)row.refs=g.grasp_references.map(t=>t.camera_mm);
      if(!scope&&step===3&&active&&g.valid_pose_6d){
        const p=g.pose_6d,c=[p.x,p.y,p.z];
        row.axes=[c,...[0,1,2].map(j=>c.map((n,k)=>n+108*g.rotation_matrix[k][j]))];
      }
      return row;
    });
  }
  function render(){
    scheduled=false;
    if(!viewer||panel.hidden||!detail||!canvas.clientWidth||!canvas.clientHeight)return;
    const ratio=Math.min(2,window.devicePixelRatio||1,Math.sqrt(3000000/(canvas.clientWidth*canvas.clientHeight)));
    const W=Math.max(1,Math.round(canvas.clientWidth*ratio)),H=Math.max(1,Math.round(canvas.clientHeight*ratio));
    if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H;clearImage()}
    nativeRatio=ratio;
    const selectedID=Number(selected()?.slice(4))||0;
    const spec={type:'view',seq:++seqNo,width:W,height:H,ratio,models:models(),...camera,moving,
      active:selectedID,review:!!scope,rejected:scope?scope.showRejected:($('showRejected3d').checked||$('state').selectedIndex===3),
      single:isSingle()?selectedID:0,raw:mode==='raw',only:mode==='only',
      candidates:!scope&&step===2&&mode!=='only'};
    viewer.postMessage(spec);status();
  }
  function queue(){
    if(scheduled)return;
    if(!panel.hidden){panel.dataset.ready='false';$('cloudSave').disabled=true}
    scheduled=true;requestAnimationFrame(render);
  }
  function navigate(){
    moving=true;clearTimeout(settler);pickText='';queue();
    settler=setTimeout(()=>{moving=false;queue()},160);
  }
  new ResizeObserver(queue).observe(panel);
  function drawOverlay(out){
    stamps=[];
    if(mode==='raw')return;
    const r=nativeRatio,W=out.width,H=out.height;
    ctx.save();
    ctx.font='600 '+(11.5*r)+'px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';
    const used=[];
    const active=Number(selected()?.slice(4));
    const ordered=out.badges.slice().sort((a,b)=>Number(b.id===active)-Number(a.id===active));
    for(const m of ordered){
      const sel=m.id===active,key=String(m.id).padStart(2,'0');
      const a=records.find(t=>id(t)===key);
      if(!a)continue;
      if(m.axes?.[0]){
        const [x,y]=m.axes[0];
        m.axes.slice(1).forEach((tip,i)=>{
          if(!tip)return;
          const [u,v]=tip;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);
          ctx.strokeStyle=['#ff625d','#30ec8f','#60acff'][i];ctx.lineWidth=1.4*r;ctx.stroke();
          ctx.fillStyle=ctx.strokeStyle;ctx.fillText('XYZ'[i],u,v-8*r);
        });
      }
      m.refs?.forEach((p,j)=>{
        if(!p)return;
        ctx.beginPath();ctx.arc(p[0],p[1],r*(sel?3:2.15),0,Math.PI*2);
        ctx.fillStyle='#df3734';ctx.fill();ctx.lineWidth=.8*r;ctx.strokeStyle='white';ctx.stroke();
        if(sel){
          const [dx,dy]=referenceOffset(p,m.anchor,11.5*r),x=p[0]+dx,y=p[1]+dy;
          ctx.lineJoin='round';ctx.strokeStyle='#272727';ctx.lineWidth=1.6*r;
          ctx.strokeText('AB'[j],x,y);ctx.fillStyle='white';ctx.fillText('AB'[j],x,y);
        }
      });
      const bw=(key.length>2?26:21)*r,bh=10*r;
      const x=Math.min(W-bw-1,Math.max(bw+1,m.anchor[0])),y=Math.min(H-bh-1,Math.max(bh+1,m.anchor[1]-(m.axes?15*r:0)));
      if(used.some(([u,v])=>Math.abs(x-u)<bw*2&&Math.abs(y-v)<bh*2))continue;
      used.push([x,y]);
      ctx.beginPath();ctx.roundRect(x-bw,y-bh,bw*2,bh*2,7*r);
      ctx.strokeStyle=sel?'#141414':'#ffffffb8';ctx.lineWidth=r;
      ctx.fillStyle=sel?'#fff':'#181818e8';ctx.fill();ctx.stroke();
      const vote=scope&&voteColors[scope.choices[a.instance_id]];
      ctx.fillStyle=vote?'rgb('+vote.join(',')+')':scope&&a.g.valid_pose_6d?'#acacad':tones[a.state];
      ctx.beginPath();ctx.arc(x-bw+8*r,y,r*3,0,Math.PI*2);ctx.fill();
      ctx.fillStyle=sel?'#141414':'white';ctx.fillText('#'+key,x+4*r,y);
      stamps.push({x,y,bw,bh,key});
    }
    ctx.restore();
  }
  function choose(key){
    if(scope){scope.onSelect('box_'+key);return}
    if(!records.some(a=>id(a)===key))return;
    selectBox(key,true);
  }
  function receive(event){
    if(event.target!==viewer)return;
    const d=event.data;
    if(d.type==='progress'){prog=d;if(!panel.hidden)status();return}
    if(d.type==='instanceError'){hiddenError=d.message;status();return}
    if(panel.hidden||d.seq!==seqNo)return;
    if(d.type==='pick'){
      if(d.id)choose(String(d.id).padStart(2,'0'));
      pickText='XYZ · '+d.xyz.map(n=>num(n,1)).join(' / ')+' mm';
      clearTimeout(pickTimeout);status();pickTimeout=setTimeout(()=>{pickText='';if(!panel.hidden)status()},4500);
      return;
    }
    if(d.type==='render'&&d.width===canvas.width&&d.height===canvas.height){
      painted=d.seq;stats=d;
      ctx.putImageData(new ImageData(new Uint8ClampedArray(d.pixels),d.width,d.height),0,0);
      drawOverlay(d);status();
    }
  }
  function start(){
    if(viewer)return;
    const reg=detail.result.registration;
    viewer=new Worker('/static/scene_worker.js?v=61');
    viewer.onmessage=receive;
    viewer.onerror=()=>{info.textContent='无法加载点云，请刷新重试';$('sceneRetry').hidden=false;viewer?.terminate();viewer=null};
    const [a,b]=detail.audit.range_mm;
    viewer.postMessage({type:'source',url:'/api/fullcloud/'+batch.id+'/'+current.i+'/',ply:link('instances.ply'),
      shape:reg.source_shape,working:reg.working_shape,K:detail.audit.projection.ray_to_working_pixel,
      centerZ:Math.max(.1,(a+b)/2000)});
  }
  function sync(){
    button.disabled=!detail;
    button.setAttribute('aria-pressed',String(enabled));
    const active=!!detail&&(!!scope||enabled);
    $('cloudScreen').hidden=enabled;
    applyMode(mode);
    panel.hidden=!active;
    if(!active){
      viewer?.postMessage({type:'pause'});
      $('cloudSave').disabled=$('cloudScreen').classList.contains('missing');return;
    }
    if(!scope)$('cloudTitle').textContent=step===1&&mode!=='raw'&&detail.result.version>=45
      ?'交互点云 · 定位结果':'交互点云';
    const key=isSingle()?focus.instance_id:'all';
    if(groupKey!==key){groupKey=key;goHome()}
    start();queue();
  }
  function clear(){
    viewer?.terminate();viewer=null;scope=null;reviewing=false;lastReview=null;
    $('orbitSlot').append(panel);panel.hidden=true;drag=null;groupKey='';
    clearTimeout(settler);clearTimeout(pickTimeout);pickText='';prog={};hiddenError='';clearImage();
    mode='full';camera=initial();seqNo++;info.textContent='';
    panel.dataset.ready='false';panel.dataset.loaded='0';
    $('cloudScreen').hidden=false;
  }
  function review(slot,options){
    if(slot){
      if(!reviewing){
        lastReview={mode,camera:{...camera},groupKey};
        reviewing=true;camera=initial();groupKey='';mode='full';pickText='';clearImage();
      }
      if(panel.parentElement!==slot)slot.append(panel);
      scope=options;
    }else{
      if(!reviewing)return;
      $('orbitSlot').append(panel);scope=null;reviewing=false;
      clearTimeout(pickTimeout);pickText='';
      if(lastReview){({mode,camera,groupKey}=lastReview);lastReview=null}
      clearImage();pickText='';
    }
    sync();
  }
  button.onclick=()=>{enabled=!enabled;draw()};
  for(const b of modes)b.onclick=()=>{applyMode(b.dataset.cloudMode);sync()};
  $('showRejected3d').onchange=queue;
  $('reset3d').onclick=goHome;
  $('sceneRetry').onclick=()=>{hiddenError='';if(viewer)viewer.postMessage({type:'retry'});else sync()};
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{
    if(!viewer||!stats||drag)return;
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,id:e.pointerId,start:{...camera},pan:e.shiftKey||e.button!==0};
  };
  canvas.onpointermove=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!drag.moved&&Math.hypot(dx,dy)<3)return;
    drag.moved=true;
    if(drag.pan){camera.dx=drag.start.dx+dx/canvas.clientWidth;camera.dy=drag.start.dy+dy/canvas.clientHeight}
    else {camera.theta=drag.start.theta+dx*.008;camera.phi=drag.start.phi-dy*.008}
    navigate();
  };
  canvas.onpointerup=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    const done=drag;drag=null;
    if(done.moved||done.pan||!viewer||painted<0)return;
    const rect=canvas.getBoundingClientRect();
    const x=Math.floor((e.clientX-rect.left)*canvas.width/rect.width),y=Math.floor((e.clientY-rect.top)*canvas.height/rect.height);
    const badge=stamps.find(b=>Math.abs(x-b.x)<=b.bw&&Math.abs(y-b.y)<=b.bh);
    if(badge)choose(badge.key);
    else viewer.postMessage({type:'pick',seq:painted,k:y*canvas.width+x});
  };
  canvas.onpointercancel=canvas.onlostpointercapture=()=>{drag=null};
  canvas.onwheel=e=>{
    e.preventDefault();
    if(!viewer)return;
    const z=Math.max(.2,Math.min(16,camera.zoom*Math.exp(-e.deltaY*.0025)));
    const rect=canvas.getBoundingClientRect(),factor=1-z/camera.zoom;
    camera.dx+=((e.clientX-rect.left)/rect.width-.5-camera.dx)*factor;
    camera.dy+=((e.clientY-rect.top)/rect.height-.5-camera.dy)*factor;
    camera.zoom=z;navigate();
  };
  canvas.ondblclick=goHome;
  function expand(){
    $('zoomContent').replaceChildren(panel);
    $('zoom').showModal();queue();
  }
  function restore(){
    if(panel.parentElement!==$('zoomContent'))return;
    $('orbitSlot').append(panel);queue();
  }
  $('cloudSave').onclick=()=>{
    if(panel.hidden)return saveImage(true);
    if(panel.dataset.ready!=='true')return message('请等待点云绘制完成');
    const a=document.createElement('a');a.download=current.key+'_3d_'+mode+'.png';a.href=canvas.toDataURL();a.click();
  };
  return {clear,sync,expand,restore,review,active:()=>enabled};
})();

