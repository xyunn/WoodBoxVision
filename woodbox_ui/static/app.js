'use strict';
const $=id=>document.getElementById(id), esc=v=>String(v??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const paths={plus:'M12 5v14M5 12h14',download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',search:'M16 16l5 5 M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0',zoom:'M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6',prev:'M15 6l-6 6 6 6',next:'M9 6l6 6-6 6'};
function icon(k,s=16){return '<svg width="'+s+'" height="'+s+'" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"><path d="'+paths[k]+'"/></svg>'}
Object.assign(paths, {
  side:'M3 5a1 1 0 0 1 1-1h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1ZM9 4v16',
  image:'M4 3h16a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1Zm-1 14 5-5 4 4 5-6 4 5M9 8a1 1 0 1 1-2 0 1 1 0 0 1 2 0',
  layers:'M2 7 12 2 22 7 12 12ZM2 12l10 5 10-5M2 17l10 5 10-5',
  boxes:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  cube:'M12 2 21 7 12 12 3 7ZM3 7v10l9 5 9-5V7M12 12v10',
  target:'M3 12h5m8 0h5M12 3v5m0 8v5M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0M12 12h.01',
  focus:'M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
  steps:'M9 5h12M9 12h12M9 19h12M3 5h1M3 12h1M3 19h1',
  reset:'M3 4v6h6M3 10a9 9 0 1 1 2 8',
  copy:'M9 9h11v12H9zM15 6V3H4v12h2',
  diagonal:'M6 18 18 6M6 6h12v12',
  down:'M6 9l6 6 6-6'
});
const controls={import:'plus',prev:'prev',next:'next',zoomRgb:'zoom',zoomCloud:'zoom',
  rgbDownload:'download',cloudSave:'download',showSide:'side',hideSide:'side',
  walk:'steps',isolate:'focus',copy:'copy',orbitBtn:'cube',reset3d:'reset'};
for(const [name,key] of Object.entries(controls)) $(name).insertAdjacentHTML('afterbegin',icon(key,17));
document.querySelector('#exports summary').insertAdjacentHTML('afterbegin',icon('download',17));
document.querySelector('#exports summary').insertAdjacentHTML('beforeend',icon('down',14));
document.addEventListener('click',event=>{
  if(!event.target.closest('#exports summary')) $('exports').open=false;
});
$('hideSide').onclick=()=>document.body.classList.add('collapsed');
$('showSide').onclick=()=>document.body.classList.remove('collapsed');
$('q').parentElement.insertAdjacentHTML('afterbegin',icon('search'));
const defaultStep=4; // 抓取参考
let isolated=false;
let batch,current,visible=[],cam='',step=defaultStep,focus=null,detail=null,records=[],seq=0,timer,msgTimer;
const camera=c=>c==='435le'?'435Le':'Femto Bolt', num=(n,d=1)=>Number(n).toFixed(d),pct=n=>num(n*100)+'%', box=n=>'#'+String(n).padStart(2,'0'), id=r=>r.instance_id.slice(4);
const titles=['原始数据','SAM3 分割','实例消歧','6D 位姿','抓取参考'];
const labels=['参考点通过','仅有位姿','已拒绝'];
const badge=r=>'<span class="badge s'+r.state+'">'+labels[r.state]+'</span>';
const reasons={
small_bounds:['外框过小','候选框面积低于图像面积的 0.4% 或 160 像素的下限。'],
mask_area:['面积异常','掩膜面积低于最小要求，或覆盖了超过 80% 的图像。'],
fragmented:['轮廓破碎','最大轮廓占比不足，缺少足够证据将分离片段视为同一箱面。'],
scattered:['区域分散','两块最大轮廓合计仍不足以覆盖 93% 的候选区域。'],
loose_parts:['共同外框填充不足','分离区域的共同外框填充率低于本批次门槛。'],
elongated:['形状过窄','短边小于 8 像素，或短边和长边的比例小于 0.34。'],
low_fill:['矩形填充不足','最大轮廓在旋转外框中的填充率低于 45%。'],
weak_mask:['分数与形状不足','SAM3 分数低于 0.65，且候选过小或矩形填充率不足 66%。'],
weak_fill:['外形证据不足','SAM3 分数低于 0.75，且矩形填充率不足 60%。'],
merged:['疑似合并多箱','较小的独立候选共同覆盖了大候选，优先保留独立区域。'],
overlap:['重复或重叠','与已选候选的交集超过较小掩膜面积的 30%，保留综合评分较高者。'],
template_cloud_insufficient:['板面轮廓不足','有效轮廓点不足，无法确定四条边的位置。'],
template_registration_unstable:['轮廓拟合不稳定','从轮廓点估计的板面中心或方向不稳定。'],
template_alignment_uncertain:['轮廓偏差过大','四边与实测点云轮廓的偏差未达要求。'],
template_edge_unsupported:['边缘证据不足','边缘优化后，四条边仍缺少足够的实测支撑。'],
template_reference_drop:['抓取边连续低点超限','抓取边内侧有连续低点，仅保留位姿，不输出 A、B 参考点。'],
flex_edge_conflict:['四边拟合冲突','边线位移、转角或长宽比例未通过复核。'],
flex_size_unconfirmed:['拟合尺寸待复核','拟合宽度或长度偏离标称尺寸超过 5%，只保留位姿。'],
surface_end_uncertain:['板面端点不稳定','深度转折不足，板面端点的中位绝对偏差超过 6 mm。'],
template_geometry_conflict:['轮廓与边线冲突','优化框与实测轮廓不一致，无法确认板面位置。'],
insufficient_plane:['参考平面不足','未能从掩膜内部恢复可靠平面。可能涉及区域过小、有效采样不足或平面估计失败。'],
mask_size_or_truncation:['尺寸或截断','板面材料跨度或轮廓范围未通过检测，箱体可能有一部分超出视野。'],
unreliable_plane:['平面不可靠','平面噪声过大，或相机的观察方向过于倾斜。'],
insufficient_four_edges:['四边支撑不足','每侧扫描 49 个截面后，四边联合评分未达到 1.05，无法稳定确定角点。'],
clipped:['角点超出画面','至少一个拟合角点位于图像有效范围外。'],
incomplete_depth_coverage:['板面点云缺测','板面缺测或边缘连续缺测达到上限。'],
incomplete_face_coverage:['板面覆盖不足','箱面内部的掩膜归属、平面内点或分段材料覆盖没有通过检查。'],
inconsistent_board_fits:['两次拟合冲突','初次拟合与板面复查对宽边方向或中心位置判断不一致，暂不输出位姿。'],
truncated_axis_conflict:['截断后长宽方向冲突','候选触及画面边缘，首次未能确定位姿，点云复查又改变了长宽方向。保留轮廓供复核，暂停输出位姿和参考点。'],
board_continues_outside:['拟合边切入板面','多个截面显示同一掩膜的板面仍延伸到拟合框外。边界未得到确认，暂停输出位姿和参考点。'],
rim_depth_mismatch:['近边深度落差过大','拟合边内侧的点云低于箱面，边线可能已落在侧壁或背景上。'],
boundary_unconfirmed:['边缘支撑不足','沿拟合边找到的有效边界证据不足。'],
rim_reference_unconfirmed:['边缘复核未通过','四边支撑、落空率或边线冲突未通过参考点检查。'],
rim_occlusion:['局部边缘遮挡','边缘出现连续遮挡，仅保留位姿。'],
mixed_depth:['深度混杂','板面内部超过 9% 的采样点与参考面存在明显深度差。'],
width_or_orientation_uncertain:['宽边方向不确定','宽度偏差超过 6.5%，或拟合长边不足宽边的 1.06 倍。'],
overlapping_faces:['相邻箱面重叠','拟合区域与更高分箱面重叠超过较小面积的 2.5%。'],
projection_reference_withheld:['视角遮挡 · 仅位姿','两块箱面在三维中分开，遮挡未消除。仅保留位姿，不输出 A/B。'],
foreground_occlusion:['前景遮挡','箱面前方出现连续的突出点云，遮挡检查未通过。'],
width_unconfirmed:['宽度待复核','宽度与标称 340 mm 的偏差超过 5%。'],
length_unconfirmed:['长度待复核','长度与标称 390 mm 的偏差超过 5%。'],
edge_backing_unconfirmed:['端部支撑不足','端部、中点内侧或宽边截面支撑未达要求。']
};
function message(s){$('toast').textContent=s;$('toast').hidden=false;clearTimeout(msgTimer);msgTimer=setTimeout(()=>$('toast').hidden=true,3800)}
async function api(path,method='GET',body){
 const opt={method,headers:{'X-Woodbox':'1'}};
 if(body instanceof File)opt.body=body;
 else if(body!==undefined){opt.headers['Content-Type']='application/json';opt.body=JSON.stringify(body)}
 const r=await fetch('/api/'+path,opt);const j=await r.json();
 if(!r.ok)throw Error(j.error||'请求失败');return j
}
let requestedFrame=null;
let requestedBox=null;
let requestedRaw=null;
let requestedStage=Number(new URLSearchParams(location.search).get('stage'));
let openReviewOnce=new URLSearchParams(location.search).get('review')==='1';
async function init(wanted){
 const runs=(await api('runs')).filter(r=>r.version===60);
 if (!runs.length) { $('health').textContent='Ubuntu 已连接'; $('runVersion').textContent='V60'; blank('暂无数据，请批量导入 RGB 图片和点云。');return;}
 $('batch').innerHTML=runs.map(r=>'<option value="'+r.id+'">'+esc(r.title)+' · '+r.total+' 帧</option>').join('');
 const query=new URLSearchParams(location.search);
 if(!wanted&&runs.some(r=>String(r.id)===query.get('run'))){
   wanted=Number(query.get('run'));
   requestedFrame=Number(query.get('frame'));
   requestedBox=query.get('box');
   if(/^\d{1,5}$/.test(query.get('raw')))requestedRaw='box_'+String(Number(query.get('raw'))).padStart(2,'0');
 }
 const selectedRun=runs.find(r=>r.id===wanted)||runs[0];
 $('batch').value=selectedRun.id;
 await changeRun()
}
async function changeRun(){
 scenes.reset();
 clearTimeout(timer);++seq;batch=null;detail=null;cam='';current=null;blank('正在读取批次…');$('view').selectedIndex=0;$('q').value='';step=defaultStep;await refresh(true)
}
async function refresh(reset=false){
 clearTimeout(timer);
 const n=Number($('batch').value);
 try{
  const b=await api('run/'+n);if(n!==Number($('batch').value))return;
  if(b.version!==60)throw Error('批次版本不匹配');
  batch=b;
  $('report').hidden=!b.has_report;
  $('report').href='/api/field-report/'+n;
  if(reset&&requestedFrame!==null){
    current=b.items[requestedFrame]||null;
    requestedFrame=null;
  }
  $('runVersion').textContent='V'+b.version;
  $('health').className='online';$('health').textContent='Ubuntu 已连接';$('csv').href='/api/poses/'+n;
  const done=b.items.filter(r=>r.poses!=null||r.error).length,failed=b.items.filter(r=>r.error).length;
  $('progress').classList.toggle('done',b.done && !failed);
  $('progress').innerHTML=(b.error?'任务异常':b.done?'处理完成':'处理中')+'　'+done+' / '+b.total+(failed?'　异常 '+failed:'')+'<progress value="'+done+'" max="'+b.total+'"></progress>';
  if(!reset&&current)current=b.items[current.i];
  filter(reset);
  if(!b.done&&!b.error)timer=setTimeout(()=>refresh(),2600);
 }catch(e){$('health').className='online offline';$('health').textContent='连接中断';timer=setTimeout(()=>refresh(reset),4000);if(reset)message(e.message)}
}
function filter(reset=false){
 if(!batch)return;
 const st=$('view').selectedIndex,query=$('q').value.trim().toLowerCase();
 visible=batch.items.filter(r=>scenes.matches(r)&&(!cam||r.cam===cam)&&(r.name+' '+r.key+' '+String(r.i+1).padStart(3,'0')).toLowerCase().includes(query)&&[true,r.refs>0,r.poses>0&&!r.refs,r.poses===0,!r.error&&r.poses==null,!!r.error][st]);
 scenes.update();
 $('total').textContent=visible.length+' 帧';
 document.querySelectorAll('#cams button').forEach(b=>b.classList.toggle('active',cam===b.dataset.c));
 const oldScroll=$('list').scrollTop,oldX=$('list').scrollLeft;
 $('list').innerHTML=visible.map(r=>'<button data-i="'+r.i+'">'+(r.poses!=null?'<img loading="lazy" src="/api/file/'+batch.id+'/'+r.i+'/thumb.jpg" alt="">':'<span class="stub"></span>')+'<span class="filename"><strong title="'+esc(r.name)+'">'+esc(r.name.replace(/^20\d{6}_/,'').replace(/\.\w+$/,''))+'</strong><small>'+camera(r.cam)+' · '+(r.error?'异常':r.poses==null?'待处理':'位姿 '+r.poses)+'</small></span><i class="dot" style="background:'+(r.refs?'#149b70':r.poses?'#db901d':r.error?'#c65145':'#b8c5cd')+'"></i></button>').join('')||'<div class="empty">无匹配帧</div>';
 $('list').scrollTop=oldScroll;$('list').scrollLeft=oldX;
 const pick=visible.includes(current)?current:visible[0];
 if(!pick){++seq;current=null;detail=null;$('frameName').textContent='无匹配帧';$('camLabel').textContent='';$('pos').textContent='';$('prev').disabled=$('next').disabled=true;blank('请更改搜索或筛选条件');return}
 if(reset||pick!==current||!detail)openFrame(pick);else mark()
}
function mark(){
 const i=visible.indexOf(current);$('pos').textContent=(i+1)+' / '+visible.length;
 $('prev').disabled=i<=0;$('next').disabled=i>=visible.length-1;
 document.querySelectorAll('#list .active').forEach(b=>b.classList.remove('active'));
 const b=$('list').querySelector('[data-i="'+current.i+'"]');if(b)b.classList.add('active')
}
function blank(msg){
 for(const key of ['json','trace','plyDownload'])$(key).removeAttribute('href');
 cloudView.clear();
 reviews.refresh();
 $('walk').disabled=true;$('empty').textContent=msg;$('empty').hidden=false;$('content').hidden=true}
function link(name){return '/api/file/'+batch.id+'/'+current.i+'/'+name}
// Keep the detector trace immutable. A recovered instance can reuse a
// parent or child ID. Review and crop always follow the retained mask.
function candidateRecord(t,g){
  const recovered=g.recovery?.accepted ? g.recovery : null;
  return {...t, g, paths:recovered?.paths??t.paths, bounds:recovered?.bounds??t.bounds,
          state:g.valid_grasp_reference?0:g.valid_pose_6d?1:2,
          reason:t.decision?.reason||g.failure_reason};
}
function recoveryInfo(record){
  const r=record?.g?.recovery;
  if(!r?.accepted)return null;
  const parent=r.parent||record.instance_id;
  const outer='#'+parent.slice(4),selected='#'+id(record);
  const inner=r.children.map(key=>'#'+key.slice(4)).join('、');
  if(r.method==='parent_recheck')return {
    name:'完整父框复核',label:inner+' 均无法独立定位，复核完整 '+outer,
    method:'子框分别未通过尺寸检查，重新用完整父框核对板面与四条边。',
    compare:r.children,retained:'完整父框',outline:'子框'
  };
  if(r.method==='child_recheck')return {
    name:'内框复核',label:'外框 '+outer+' 尺寸异常，复核内部 '+selected,
    method:'外框未通过尺寸检查，使用内部候选的原始掩膜重新检查三维箱面。',
    compare:[parent],retained:'内框',outline:'外框'
  };
  return {
    name:'差集恢复',label:'差集恢复 · '+outer+' 扣除 '+inner+' → '+selected,
    method:'原始掩膜未通过尺寸检查。扣除被包含的候选，去掉细小连接，再用剩余区域复核三维箱面。',
    compare:r.children,retained:'恢复区域',outline:'扣除来源'
  };
}
async function openFrame(r){
 const k=++seq;current=r;detail=null;focus=null;records=[];isolated=false;mark();
 const el=$('list').querySelector('.active');
 if(el && el.parentElement.scrollHeight>el.parentElement.clientHeight)el.scrollIntoView({block:'nearest'});
 else if(el) el.parentElement.scrollLeft=el.offsetLeft-el.parentElement.offsetLeft;
 $('frameName').textContent=r.name;$('camLabel').textContent=camera(r.cam);$('state').selectedIndex=0;
 scenes.frame(r);
 blank(r.error||'等待本帧处理…');if(r.poses==null)return;
 try{
  const d=await api('detail/'+batch.id+'/'+r.i);if(k!==seq)return;
  if(d.result.version!==batch.version)throw Error('帧与批次版本不匹配');
  detail=d;
  const geo=new Map(d.result.instances.map(o=>[o.instance_id,o]));
  records=d.trace.filter(t=>geo.has(t.instance_id)).map(t=>candidateRecord(t,geo.get(t.instance_id)));
  records.sort((a,b)=>a.state-b.state||Number(id(a))-Number(id(b)));
  $('walk').disabled=false;
  $('afterCount').textContent=records.length;
  $('afterCount').title='实例消歧后保留的木箱候选';
  focus=records.find(a=>id(a)===requestedBox)||records[0];
  requestedBox=null;$('content').hidden=false;$('empty').hidden=true;
  $('plyDownload').href=link('instances.ply');$('json').href=link('result.json');$('trace').href=link('trace.json');
  document.querySelector('.table-scroll').scrollTop=0;
  renderSelection();
  if(focus&&focus!==records[0])selectBox(id(focus),true);
  reviews.refresh();
  if(openReviewOnce){openReviewOnce=false;$('reviewBtn').click()}
  else if(Number.isInteger(requestedStage)&&requestedStage>=1&&requestedStage<=11&&focus){
    const start=requestedStage-1;
    requestedStage=null;
    openAnalysis(start);
  }
  else if(requestedRaw){
    const key=requestedRaw;
    requestedRaw=null;
    if(d.trace.some(t=>t.instance_id===key))openAnalysis(2,key);
    else message('当前帧无此原始掩膜编号');
  }
 }catch(e){if(k===seq)blank(e.message)}
}
const stageNames=['数据配对与对齐','SAM3 文本分割','实例消歧','掩膜与点云对应','箱面平面估计','截面采样','RGB 选边与点云复核','板面与边缘复核','相邻冲突与遮挡','6D 位姿与参考点','实例点云导出'];
function syntheticDemo(){return current?.source==='synthetic'}
function stageName(index){return index===1&&syntheticDemo()?'预置掩膜':stageNames[index]}
const failAt={template_cloud_insufficient:5,template_registration_unstable:5,template_alignment_uncertain:5,
  template_edge_unsupported:6,template_geometry_conflict:6,surface_end_uncertain:6,flex_edge_conflict:6,insufficient_plane:4,mask_size_or_truncation:6,unreliable_plane:5,insufficient_four_edges:6,clipped:6,incomplete_face_coverage:7,incomplete_depth_coverage:7,mixed_depth:7,width_or_orientation_uncertain:7,inconsistent_board_fits:7,truncated_axis_conflict:7,board_continues_outside:7,rim_depth_mismatch:7,boundary_unconfirmed:7,overlapping_faces:8,foreground_occlusion:8};

function failedStep(a){
  return failAt[a.reason];
}
function decisionStep(a){
  return failedStep(a) ?? (a.g.valid_pose_6d ? 9 : null);
}
function filteredRecords(){
  const filter=$('state').selectedIndex;
  return records.filter(a=>!filter||a.state===filter-1);
}
function table(){
  $('candidates').querySelectorAll('thead th')[1].textContent=syntheticDemo()?'掩膜来源':'SAM3 置信度';
  const list=filteredRecords();
  if(!list.includes(focus))focus=list[0];
  if(!focus) isolated=false;
  $('body').innerHTML=list.map(a=>{
    const review=a.g.occlusion_review;
    const part=review?.regions.find(p=>p.reason!=='neighbor_step');
    const cause={neighbor_cover:'压边风险',neighbor_projection:'视角遮挡',unconfirmed_cover:'邻箱遮挡待核',interior:'前景深入箱面',footprint_intrusion:'轮廓侵入',short_or_corner:'角部或局部遮挡',wide_or_displaced:'边缘窄带不符'};
    const why=a.reason==='template_reference_drop'&&a.g.reference_depth?.bad_run?'抓取边连续无支撑':
      a.reason==='foreground_occlusion'&&review?(cause[part?.reason]||'遮挡来源不明'):
      (reasons[a.reason]?.[0]||a.reason||(review?.kind==='neighbor_step'?'邻箱高差复核通过':'双侧支撑通过'));
    return '<tr tabindex="0" data-r="'+id(a)+'" aria-selected="'+(focus===a)+'" class="'+(focus===a?'chosen':'')+'">'+
      '<td>#'+id(a)+'</td><td'+(a.g.recovery?.accepted?' title="原始 SAM3 掩膜的分数"':'')+'>'+(syntheticDemo()?'预置':pct(a.confidence))+'</td><td>'+badge(a)+'</td><td>'+esc(why)+'</td><td>'+icon('next',14)+'</td></tr>';
  }).join('')||'<tr><td colspan="5" class="empty">没有此类候选</td></tr>';
}
function renderSelection(){
  table();
  draw();
  inspect();
}
function selectBox(t,scroll=false){
  const picked=records.find(a=>id(a)===t);
  if(!picked)return;
  focus=picked;
  if(!filteredRecords().includes(picked))$('state').selectedIndex=0;
  if(step<2)step=2;
  renderSelection();
  const row=$('body').querySelector('.chosen');
  if(scroll && row){
    const scroller=document.querySelector('.table-scroll');
    const bounds=scroller.getBoundingClientRect(), item=row.getBoundingClientRect();
    if(item.top<bounds.top+36||item.bottom>bounds.bottom)scroller.scrollTop+=item.top-bounds.top-40;
  }
}
function boardDimensions(pair){
  return pair?.length===2&&pair.every(Number.isFinite)
    ?pair.map(v=>String(Number(num(v)))).join(' × ')+' mm':'—';
}
function fitDimensions(fit,boundary,measure){
  return [
    ['最终拟合宽 × 长',boardDimensions(measure?.fitted_mm??boundary?.fitted_mm??fit?.model_mm)],
    ['XYZ 复核宽 × 长',boardDimensions(measure?.observed_mm??fit?.observed_mm)]
  ];
}
function posePanel(g,boundary,measure){
  const pose=g.pose_6d;
  let html='<div class="row subhead"><b>6D 位姿</b><span>相机坐标系 · mm / °</span></div>'+
    '<div class="grid">'+['X','Y','Z','Rx','Ry','Rz'].map((k,i)=>
      '<div class="cell"><span>'+k+'</span><b>'+num(pose[k.toLowerCase()],2)+(i>=3?'°':'')+'</b></div>').join('')+'</div>';
  if(g.valid_grasp_reference){
    const [a,b]=g.grasp_references.map(r=>r.camera_mm);
    const length=Math.hypot(...b.map((v,i)=>v-a[i]));
    html+='<div class="row subhead"><b>抓取参考点</b><span>AB 间距 '+num(length,2)+' mm　相机坐标系 · mm</span></div>'+
      '<div class="refgrid"><span></span><span>X</span><span>Y</span><span>Z</span><span>方位角</span><span>仰角</span>'+
      g.grasp_references.map((ref,i)=>'<b class="ref">'+['A','B'][i]+'</b>'+
        ref.camera_mm.map(v=>'<b>'+num(v)+'</b>').join('')+
        '<b>'+(ref.azimuth_deg==null?'—':num(ref.azimuth_deg)+'°')+'</b><b>'+num(ref.elevation_deg)+'°</b>').join('')+'</div>';
  }
  if(g.size_fit){
    const fit=g.size_fit;
    const info=boundary?'原点为拟合板面中心，绕法线有 180° 对称。':'原点取模型板面中心，尺寸复核使用实测边间距。绕法线有 180° 对称，仅供视觉参考。';
    return html+'<div class="fitSizes">'+fitDimensions(fit,boundary,measure).map(([label,value])=>
      '<div><span>'+label+'</span><b>'+value+'</b></div>').join('')+'</div><p class="note">'+info+'</p>';
  }
  return html+'<p class="note">板面宽 × 长 '+g.measured_width_length_mm.map(n=>num(n)).join(' × ')+' mm · 180° 对称 · 仅供视觉参考</p>';
}
function inspect(){
  const a=focus;
  $('who').textContent=a?'木箱 #'+id(a):'候选详情';
  $('status').innerHTML=a?badge(a):'';
  $('copy').disabled=!a;
  if(!a){$('details').innerHTML='<div class="empty">当前无可选候选</div>';return}
  const b=detail.audit.boxes[a.instance_id],g=a.g,stop=decisionStep(a);
  let html=candidateCard(a,b,detail.result.registration);
  if(g.occlusion_review?.kind==='separated_projection'){
    html+='<button id="whyStep" class="linkStep">查看第 9 步的视角遮挡 '+icon('diagonal',15)+'</button>';
  }
  if(g.occlusion_review?.kind==='neighbor_step'){
    const review=g.occlusion_review;
    html+='<button id="whyStep" class="linkStep">邻箱高差复核 · 遮挡 '+num(100*review.raw_ratio,2)+'% → '+num(100*review.remaining_ratio,2)+'% '+icon('diagonal',15)+'</button>';
  }
  const recovery=recoveryInfo(a);
  if(recovery)html+='<button id="whyRecovery" class="linkStep">'+esc(recovery.label)+icon('diagonal',15)+'</button>';
  const registration=g.registration_fit||b.registration_fit;
  if(registration)html+='<div class="measure"><span>板面配准</span><b>'+esc(contourFit.label(registration))+'</b></div>';
  if(g.valid_pose_6d)html+=posePanel(g,b.boundary||g.boundary,b.template_fit||g.template_fit);
  else {
    html+='<div class="measure"><span>掩膜内有效深度</span><b>'+b.known.toLocaleString()+' / '+b.area.toLocaleString()+'（'+pct(b.known/b.area)+'）</b></div>'+
      '<div class="measure"><span>6D 位姿与抓取参考点</span><b>未输出</b></div>';
    if(!b.cloud)html+='<p class="note">当前候选缺少可投影的测量点，点云视图无法显示该编号。</p>';
  }
  html+=rescanCard(b,detail.result.registration);
  if(b.template_fit&&stop!==4)
    html+='<button id="whyTemplate" class="linkStep">查看'+esc(stageName(5))+icon('diagonal',15)+'</button>';
  if(g.size_fit&&g.valid_pose_6d)html+='<button id="whySize" class="linkStep">查看'+esc(stageName(6))+icon('diagonal',15)+'</button>';
  if(stop!=null)html+='<button id="whyWalk" class="linkStep">'+['查看位姿计算','查看参考点复核','查看拒绝步骤'][a.state]+icon('diagonal',15)+'</button>';
  $('details').innerHTML=html;
  if($('whyRecovery'))$('whyRecovery').onclick=()=>openAnalysis(2);
  if($('whyTemplate'))$('whyTemplate').onclick=()=>openAnalysis(5);
  if($('whySize'))$('whySize').onclick=()=>openAnalysis(6);
  if($('whyStep'))$('whyStep').onclick=()=>openAnalysis(8);
  if($('whyWalk'))$('whyWalk').onclick=()=>openAnalysis(stop);
}
$('copy').onclick=async()=>{
  if(!focus)return;
  try{
    await navigator.clipboard.writeText(JSON.stringify(focus.g,null,2));
    message('已复制木箱 #'+id(focus)+' 的结果');
  }catch{message('无法访问剪贴板，请从导出菜单下载本帧 JSON')}
};
function move(delta){const r=visible[visible.indexOf(current)+delta];if(r)openFrame(r)}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
$('batch').onchange=changeRun;$('view').onchange=$('q').oninput=()=>filter();
$('list').onclick=e=>{if(!batch)return;const b=e.target.closest('[data-i]');if(b)openFrame(batch.items[+b.dataset.i])};
$('cams').onclick=e=>{const b=e.target.closest('[data-c]');if(b){cam=b.dataset.c;filter()}};

$('flow').onclick=e=>{
  const b=e.target.closest('[data-step]');
  if(!b)return;
  step=Number(b.dataset.step);
  if(step<2)isolated=false;
  renderSelection();
};
$('isolate').onclick=()=>{isolated=!isolated;draw()};
$('state').onchange=renderSelection;
$('body').onclick=e=>{
  const row=e.target.closest('[data-r]');
  if(row) selectBox(row.dataset.r);
};
$('body').onkeydown=e=>{
  if(e.key==='Enter'||e.key===' '){
    e.preventDefault();
    e.target.click();
    $('body').querySelector('.chosen')?.focus({preventScroll:true});
  }
};
function zoom(pane){
  if($(pane).matches('.loading,.unavailable,.missing'))return;
  const node=$(pane).cloneNode(true);
  const [h,w]=detail.result.registration.working_shape;
  node.style.setProperty('--ratio',w/h);
  node.removeAttribute('id');
  node.querySelectorAll('[id]').forEach(e=>e.removeAttribute('id'));
  node.dataset.source=pane;
  $('zoomContent').replaceChildren(node);
  if(!$('zoom').open)$('zoom').showModal();
}
$('zoomRgb').onclick=()=>zoom('rgbScreen');
$('zoomCloud').onclick=()=>{
  if($('orbit').hidden)zoom('cloudScreen');
  else cloudView.expand();
};
for(const pane of ['rgbScreen','cloudScreen'])$(pane).onclick=e=>{
  const raw=e.target.closest('[data-raw]');
  if(raw)return openAnalysis(1,raw.dataset.raw);
  const target=e.target.closest('[data-mask]');
  if(target)selectBox(target.dataset.mask,true);
  else zoom(pane);
};
$('closeZoom').onclick=()=>$('zoom').close();
$('zoomContent').onclick=e=>{
  if(e.target.closest('#orbit'))return;
  const target=e.target.closest('[data-mask]');
  if(!target){$('zoom').close();return}
  const pane=e.target.closest('[data-source]').dataset.source;
  selectBox(target.dataset.mask,true);
  zoom(pane);
};
$('zoom').onclose=()=>cloudView.restore();
document.addEventListener('keydown',e=>{
  if(document.querySelector('dialog[open]')||['INPUT','SELECT'].includes(e.target.tagName))return;
  if(e.key==='Escape')$('exports').open=false;
  if(e.key==='ArrowLeft')move(-1);
  if(e.key==='ArrowRight')move(1);
});

