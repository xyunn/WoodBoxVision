'use strict';
function openAnalysis(start=0,raw=null){
  if(!detail)return;
  analysis.open(start,raw);
}
const analysis=(()=>{
const sideNames=['−X','+X','−Y','+Y'];
function sideLabels(q,w){
  const center=[0,1].map(j=>q.reduce((s,p)=>s+p[j],0)/4);
  return [3,1,0,2].map((edge,i)=>{
    const [x,y]=center.map((v,j)=>.5*(q[edge][j]+q[(edge+1)%4][j])*.76+.24*v);
    return '<text x="'+x+'" y="'+y+'" font-size="'+w/58+'" font-weight="600" dominant-baseline="middle" text-anchor="middle" fill="white" stroke="#202020" stroke-width="4" paint-order="stroke">'+sideNames[i]+'</text>';
  }).join('');
}
const signed=(n,d=2)=>Number.isFinite(n)?(n>=.5*10**(-d)?'+':'')+num(n,d):'—';
let which=0,rawId=null;
const sep=(v,k=1)=>v?.map(x=>num(x,k)).join(' / ')||'—',fmt=x=>x.toLocaleString('zh-CN');
const metric=(k,v,pass)=>'<div class="measure"><span>'+k+'</span><b class="'+(pass===false?'bad':'')+'">'+v+'</b></div>';
const stats=arr=>arr.map(x=>metric(...x)).join('');
const rowMetrics=rows=>rows.map(r=>[esc(r.name),esc(r.value+' · '+r.limit),r.pass]);
const sideCheck=(name,a,b,cut)=>['A / B '+name,pct(a)+' / '+pct(b)+' · ≥ '+pct(cut),Math.min(a,b)>=cut];
const check=(label,v,cut,lt=false)=>[label,pct(v)+(lt?' · 最多 ':' · 至少 ')+pct(cut),lt?v<=cut:v>=cut];
function rawCheck(t){
 const options=detail.trace.map(b=>{
   const info=recoveryInfo(records.find(r=>r.instance_id===b.instance_id));
   const status=info?.name||(b.decision?reasons[b.decision.reason]?.[0]||b.decision.reason:'保留');
   return '<option value="'+b.instance_id+'" '+(t===b?'selected':'')+'>#'+id(b)+'　'+(syntheticDemo()?'预置':num(b.confidence*100,2)+'%')+'　'+esc(status)+'</option>';
 }).join('');
 return '<label for="rawPick">原始掩膜</label><select id="rawPick">'+options+'</select>';

}
// Keep the walkthrough readable without losing any of the recorded checks.
function purpose(k,recovery,g){
 switch(k){
  case 0:return '匹配同一帧的照片和点云，检查两者是否对齐。';
  case 1:return syntheticDemo()?'演示使用预置的矩形区域，跳过 SAM3 推理。':detail.trace.length?'用 SAM3 在照片中标出可能是木箱的区域。':'SAM3 在这张照片中没有找到木箱候选。';
  case 2:return recovery?'重新检查重叠区域，分出属于当前木箱的部分。':
    '筛除重复、破碎或合并多个木箱的区域，保留 '+records.length+' 个候选。';
  case 3:return '从选中区域提取有深度数据的三维点。';
  case 4:return '结合内部和边缘的点云，估计顶板的位置和倾斜角度。';
  case 5:return '沿候选轮廓逐条扫描截面，找出板面在每个截面上的终点。';
  case 6:return '沿截面寻找明暗分界，用点云检查内侧支撑和高度变化，拟合木箱四边。';
  case 7:return '检查框内是否有完整的板面，四条边是否有足够的点云支撑。';
  case 8:return g?.occlusion_review?.kind==='neighbor_step'?
    '检查箱面遮挡，排除由邻箱高差造成的重叠。':'检查邻箱是否侵入或遮挡当前箱面。';
  case 9:return '计算木箱的位置和朝向，复核抓取参考点 A、B。';
  case 10:return '将每个定位成功的木箱单独标记到点云中。';
 }
}
// Changing detail visibility must not reset the 3D camera or reload the cloud.
function showMeasurements(open){
 const panel=$('paper'),toggle=$('measureToggle');
 panel.classList.toggle('showMeasures',open);
 toggle.setAttribute('aria-expanded',String(open));
 toggle.textContent=open?'收起详情':'测量详情';
 $('more').hidden=!open;
 $('readings').hidden=!open&&!panel.classList.contains('hasResult');
}
$('measureToggle').onclick=()=>showMeasurements($('measureToggle').getAttribute('aria-expanded')!=='true');
function update(){
 const a=records.find(v=>v.instance_id===$('chooseBox').value),g=a?.g,b=a?detail.audit.boxes[a.instance_id]:null;
 const k=which,reg=detail.result.registration,u=detail.audit,proj=u.projection;
 const names=stageNames.map((_,i)=>stageName(i)),fixed=detail.result.version>=41;
 const rim=b?.boundary||g?.boundary;
 const registration=g?.registration_fit||b?.registration_fit;
 const direct=k===5||k===6;
 const fit=rim ? g?.size_fit||b?.size_fit : b?.size_fit||g?.size_fit;
 const examiningRaw=k<=2 && detail.trace.find(v=>v.instance_id===rawId)?.decision;
 const stop=examiningRaw?2:a?(failedStep(a)??10):2;
 const rejected=k===stop&&stop<10&&(a||examiningRaw);
 const t=detail.trace.find(x=>x.instance_id===rawId)||detail.trace[0];
 $('walkIndex').textContent='步骤 '+(k+1)+' / '+names.length;
 $('backStep').disabled=k===0;$('forwardStep').textContent=k===stop?'完成':'下一步';
 $('steps').innerHTML=names.map((s,i)=>'<button data-j="'+i+'" '+(i>stop?'disabled title="未执行"':'')+' class="'+(i===k?'here ':'')+(stop===i&&i<10?'halt':'')+'"><small>'+String(i+1).padStart(2,'0')+'</small>'+s+(i>stop?'<em>未执行</em>':stop===i&&i<10?'<em>停止</em>':i===9&&a?.state===1?'<em>待复核</em>':'')+'</button>').join('');
 $('topic').textContent=names[k];
 const recovery=k===2&&t&&!t.decision&&a?.instance_id===t.instance_id ? recoveryInfo(a) : null;
 const rawStep=k===1||k===2;
 $('auditFile').href=link(recovery?'result.json':rawStep?'trace.json':'audit.json');
 $('auditFile').textContent=recovery?'导出复核记录':rawStep?'导出掩膜记录':'导出测量记录';
 $('rawChooser').replaceChildren();
 const projected=g?.occlusion_review?.kind==='separated_projection';
 let overlay='',method='',note='',metrics=[],more='',exports='';
 const poseRows=[];
 const [h,w]=reg.working_shape,marks=$('marks');marks.setAttribute('viewBox','0 0 '+w+' '+h);
 // Only the SAM3 step uses the original trace for kept candidates.
 const resolved=v=>k===2&&!v.decision ? records.find(r=>r.instance_id===v.instance_id)||v : v;
 const contour=(v,color='#44e9bb',fill=.1)=>shape(resolved(v).paths,color,fill);
 const amber='#ffbb39',mint='#36edb2',red='#ff705a';
 if(k===0){
  
  method='通过文件指纹或同名文件找到点云，再核对像素排列、颜色和投影误差。';
  const projection=(label,median,p95)=>[
    [label+'中位误差',num(median,5)+' px · ≤ 3 px',median<=3],
    [label+' P95',num(p95,5)+' px · ≤ 8 px',p95<=8]
  ];
  note='';
  metrics=[['配对方式',current.source==='index'?'索引指纹':'新文件配准核验'],['原始分辨率',reg.source_shape.slice().reverse().join(' × ')],['工作分辨率',w+' × '+h],['深度单位','米 × 1,000 → 毫米'],['有效点',fmt(u.valid)+' / '+fmt(u.total)],['颜色平均绝对误差',num(reg.sampled_rgb_mae,3)+' · ≤ 8',reg.sampled_rgb_mae<=8],...projection('原始投影',reg.reprojection_median_px,reg.reprojection_p95_px),...projection('工作网格',proj.median_px,proj.p95_px),['工作网格验证样本',fmt(proj.validation_samples)]];
  more='<h3>投影到工作图像</h3><p>原图至少抽到 100 个有效点，工作网格至少 60 个。横向、纵向采样跨度都须达到对应边长的 35%。验证样本只占抽样点的一部分。投影矩阵须满秩，两个尺度均为正，工作网格的二维线性变换条件数应小于 10。</p><p>将 [ X/Z, Y/Z, 1 ] 右乘下列矩阵，得到工作图像中的像素坐标。拟合与验证使用交错采样点。这是本帧的投影估计，不能替代手眼标定。</p><pre>'+proj.ray_to_working_pixel.map(v=>sep(v,5)).join('\n')+'</pre>'
 }else if(k===1||k===2){
  method=k===1?'将 RGB 图像输入 SAM3，使用文本提示 wooden crate。保留模型返回的非空掩膜，并按置信度从高到低编号。':'先筛查面积、连通性、形状和矩形填充率，再识别包含多个独立箱面的合并掩膜，最后压制重复区域。保留原始编号，便于回查。';
  for(const v of detail.trace)if(v!==t&&(k===1||!v.decision)&&!recovery?.compare.includes(v.instance_id))
    overlay+=contour(v,'#dedede',.04);
  if(t){
    const [x,y,x1,y1]=resolved(t).bounds;
    const anchor=recovery&&b?.rgb||[(x+x1)/2,(y+y1)/2];
    overlay+=contour(t,t.decision&&k===2?red:mint,.29)+fitBadge({...t,state:t.decision&&k===2?2:0},anchor,w,h,[],true);
  }
  const discarded=detail.trace.filter(x=>x.decision);
  metrics=k===1?[['模型','SAM3 · 1008 px'],['文本提示','wooden crate'],['返回非空掩膜',detail.trace.length],['所选原始编号',t?'#'+id(t):'无'],['置信度',t?num(t.confidence*100,2)+'% · 门槛 25%':'无候选 · 门槛 25%'],['外框左上与右下 • px',t?t.bounds.join(', '):'—']]:
  [['输入掩膜',detail.trace.length],['形态过滤',discarded.filter(v=>!['overlap','merged'].includes(v.decision.reason)).length],['合并多箱',discarded.filter(v=>v.decision.reason==='merged').length],['重叠压制',discarded.filter(v=>v.decision.reason==='overlap').length],['保留候选',records.length]];
  note='根据 SAM3 运行时保存的轮廓回放。下方可单独检查每个原始编号。';
  if(syntheticDemo()){
    note='合成数据仅用于演示。';
    if(k===1){
      method='演示使用预置掩膜，跳过 SAM3 推理。';
      metrics=[['来源','合成示例'],['预置掩膜',detail.trace.length],['所选编号',t?'#'+id(t):'无']];
    }
  }
  if(t)$('rawChooser').innerHTML=rawCheck(t);
  else more='<p>模型没有返回非空掩膜。</p>';
  if(recovery){
    method=recovery.method;
    for(const source of detail.trace.filter(v=>recovery.compare.includes(v.instance_id))){
      overlay+=shape(source.paths,amber,0,'stroke-dasharray="6 5" pointer-events="none"',1.3);
    }
    note='绿色为'+recovery.retained+'，黄色虚线标记'+recovery.outline+'。';
  }else if(k===2&&(t?.decision?.rect||(!t?.decision&&t?.pair_check?.rect))){
    overlay+=shape([t.decision?.rect||t.pair_check.rect],amber,0,'stroke-dasharray="7 4" pointer-events="none"',2);
    note=(t.decision?'红色':'绿色')+'为选中掩膜，黄虚线为两个最大轮廓的共同外框。框内未被掩膜覆盖的部分会降低填充率。';
  }else if(k===2&&t?.decision?.winner){
    const retained=detail.trace.find(v=>Number(id(v))===t.decision.winner);
    if(retained)overlay+=contour(retained,mint,.13);
    note=retained&&resolved(retained).g?.recovery?.accepted
      ? '红色为被移除的候选，绿色为复核后保留的区域。重叠率按原始掩膜计算。'
      : '红色为当前候选，绿色为优先保留的候选。重叠率以较小掩膜为分母。';
  }else if(k===2&&t?.decision?.children){
    for(const v of detail.trace)if(t.decision.children.includes(Number(id(v))))overlay+=contour(v,mint,.12);
    note='红色为大框，绿色为参与联合覆盖计算的子候选。';
  }else if(k===2){
    note=t?.decision?'红色为本步移除的掩膜，白色为保留的候选。':'绿色为当前候选，白色为其他保留的候选。';
  }else note=t?'绿色为所选掩膜，白色为其他掩膜。':'';
  if(k===1&&!syntheticDemo())more+='<p>原始图像按比例缩至最长边不超过 1440 px，再输入 SAM3。这里回放运行时记录的模型输出，未记录网络内部的注意力图或各层激活值。</p>';
  if(k===2&&t&&!t.decision&&!recovery){
    const minArea=Math.ceil(Math.max(160,.004*w*h));
    const area=b?.area;
    metrics.unshift(['所选掩膜像素',Number.isFinite(area)?fmt(area)+' px²':'未记录'],
      ['允许掩膜像素',fmt(minArea)+' 至 '+fmt(Math.floor(.8*w*h))+' px²']);
  }
  if(k===2)more+='<details class="ruleGuide"><summary>查看完整的实例消歧标准</summary>'+maskGuide(reg,detail.result.min_pair_fill)+'</details>';
 }else if(k===3){
  overlay=contour(a,'white',.03);
  method='在保留的二值掩膜内提取有限且 Z 大于零的三维点。缺测点不会被补成箱面，也不会被视为可进入的空间。';
  metrics=[['候选区域',fmt(b.area)+' px'],['有效 XYZ',fmt(b.known)],['有效点比例',pct(b.known/b.area)],['缺测点',fmt(b.area-b.known)],['深度 P5 / P50 / P95 · mm',sep(b.depth_mm,0)],['点云视图内有效点',fmt(b.visible)]];
  metrics.unshift(['有效点条件','X、Y、Z 有限，Z > 0'],['整箱有效点比例门槛','本步不设下限']);
  note='白线为当前候选的轮廓。';
  more='<p>本步按配对坐标取点。能否恢复箱面由下一步的内部有效采样、平面支撑和分布共同判断。</p>';
 }else if(k===4){
  const dense=detail.result.version>=57;
  method=dense?'从内部点生成候选平面，用内部和边缘的点共同投票。精修时降低边缘点的权重，减少箱侧和凸起结构的影响。':
    '在掩膜内部采样，按内点数选择候选平面，再用靠近平面的点分轮修正。';
  const sampleDots=(pts,color,r)=>(pts||[]).map(p=>dot(p,r,color,'#10254188')).join('');
  overlay=contour(a,mint,.13)+sampleDots(b.samples,'#fff',2.35)+sampleDots(b.edge_samples,'#4397ff',3.1);
  note='绿色为掩膜。'+planeSampleLegend(b);
  metrics=b.bbox?[['外框短边',Math.min(...b.bbox.slice(2))+' px · 至少 42',Math.min(...b.bbox.slice(2))>=42]]:[];
  if(b.normal)metrics.push(['平面内点容差','±'+planeMM(planeGate(b))+' mm']);
  if(dense&&Number.isFinite(b.interior))metrics.push(['采样位置总数',fmt(b.interior)]);
  if(Number.isFinite(b.sample_points))metrics.push(['有效采样总数',fmt(b.sample_points)+' · 至少 120',b.sample_points>=120]);
  if(Number.isFinite(b.core_sample_count))metrics.push(['内部采样',fmt(b.core_sample_count)]);
  if(Number.isFinite(b.edge_sample_count))metrics.push(['边缘采样',fmt(b.edge_sample_count)]);
  if(Number.isFinite(b.edge_weight))metrics.push(['精修时单个边缘点的权重',pct(b.edge_weight)+'（相对内部点）']);
  if(b.rounds?.length&&Number.isFinite(b.edge_inlier_count))metrics.push(['末次筛选边缘内点',fmt(b.edge_inlier_count)]);
  if(b.stride)metrics.push([dense?'内部采样步长':'采样步长',b.stride+' px']);
  if(b.edge_stride)metrics.push(['边缘采样步长',b.edge_stride+' px']);
  if(Number.isFinite(b.edge_band_px))metrics.push(['边缘带向内延伸',b.edge_band_px+' px']);
  if(Number.isFinite(b.edge_guard_px))metrics.push(['跳过最外层',b.edge_guard_px+' px']);
  if(b.hypotheses!=null){
    const count=b.hypothesis_count??(dense?null:64);
    const voteGate=b.plane_votes_mm??(dense?null:3);
    metrics.push(['有效平面假设',b.hypotheses+(count!=null?' / '+count:'')+' · 至少 1',b.hypotheses>=1]);
    if(voteGate!=null)metrics.push(['投票容差','±'+voteGate+' mm']);
    if(Number.isFinite(b.plane_sample))metrics.push(['最优假设内点',(b.votes??'—')+' / '+b.plane_sample]);
  }
  for(const [i,[v,n]] of (b.rounds||[]).entries()){
    const limit=Math.max(60,Math.ceil(.48*b.sample_points));
    metrics.push(['第 '+(i+1)+' 轮内点 · ±'+planeMM(v)+' mm',fmt(n)+' · 至少 '+fmt(limit),n>=limit]);
  }
  if(Number.isFinite(b.core_noise_mm))metrics.push(['内部残差噪声',num(b.core_noise_mm,3)+' mm']);
  if(b.normal)metrics.push(['法向量',sep(b.normal,4)],['平面偏移 d',num(b.offset)+' mm'],['残差噪声',num(b.noise,3)+' mm']);
  if(Number.isFinite(b.material_gate_mm))metrics.push(['轮廓提取容差','±'+planeMM(b.material_gate_mm)+' mm']);
  if(Number.isFinite(b.plane_material_count))metrics.push(['近板面有效点',fmt(b.plane_material_count)+' · 至少 120',b.plane_material_count>=120]);
  if(Number.isFinite(b.projection_invalid_count))metrics.push(['无效轮廓投影',b.projection_invalid_count+' · 须为 0',b.projection_invalid_count===0]);
  if(Number.isFinite(b.initial_short_mm))metrics.push(['平面外框短边',num(b.initial_short_mm,2)+' mm · ≥ 40 mm',b.initial_short_mm>=40]);
  more='<p>每轮至少需要 60 个内点，且占有效样本总数的 48% 以上。图中只标出部分采样点。</p>'+
    (dense&&b.normal?'<p>黄色点超出平面内点容差，仍可能参与轮廓提取。</p>':'');
 }else if(direct){
  const view=templateFit.stage(k,b,fit,detail.result.version);
  ({method,overlay,note,metrics,more}=view);
  if(view.result)overlay+=sideLabels(view.result,w);
  if(view.checks.length)more='<details class="remaining"><summary>本步实测值与通过标准</summary>'+
     stats(view.checks)+'</details>'+more;
 }else if(k===5){
  method='把外轮廓沿相机射线投到箱面上，在平面坐标系中估算初始矩形。检查尺寸、材料跨度、噪声与观测角度，决定是否继续搜索四条边。';
  overlay=contour(a,mint,.05)+shape([b.initial],amber,0,'stroke-dasharray="7 4"',2);
  note='绿色为掩膜，黄色虚线为初始矩形。此时还没有确定最终箱面。';
  metrics=[['标称宽 × 长','340 × 390 mm'],...rowMetrics(seedChecks(b)),['平面噪声',num(b.noise,2)+' mm · ≤ 4 mm',b.noise<=4],['正视程度',num(b.facing,3)+' · ≥ 0.48',b.facing>=.48]];
  if(b.span_limits_mm){
    method='将掩膜轮廓投影到板面，再单独测量靠近板面的点云跨度。轮廓可包含突出结构，点云的两个跨度都需要符合单箱范围。';
    note='绿色为掩膜，黄色虚线为初始矩形。以毫米计的实测板面范围见右侧。';
    metrics[1][0]='外轮廓宽度'; metrics[2][0]='外轮廓长度';
    if(b.rescan?.accepted){metrics[1][0]='复查板面宽度';metrics[2][0]='复查板面长度';}
  }
  more='<p>宽度、长度与材料跨度均按未舍入的实测值比较，恰好等于范围端点也不通过。通过初筛后仍要核对四边、板面覆盖和遮挡。</p>';
 }else if(k===6){
  method='每侧在中央 78% 范围取 49 个截面，沿法向每 2 mm 检查图像及点云变化。在 −6° 到 +6° 范围内每 0.5° 试一次，共用同一转角联合选择两组对边。';
  if(fixed)method='在三维板面上平移、旋转 340 × 390 mm 的矩形。每侧扫描 49 个截面，按边界支撑率加权求中心，再综合四边支撑和偏移误差选择转角。';
  overlay=shape([b.initial],'white',0,'stroke-dasharray="7 5"',1);
  if(b.quad)overlay+=shape([b.quad],mint,0);
  metrics=[['最优角度修正',num(b.angle)+'°'],['四边联合评分',num(b.joint_score,3)+' · 至少 1.05',b.joint_score>=1.05]];
  if(fit&&!rim){
    metrics.unshift(...fitDimensions(fit));
    metrics.push(['中心移动',Number.isFinite(fit.center_shift_mm)?num(fit.center_shift_mm,2)+' mm':'无法对照'],
      ['转角变化',Number.isFinite(fit.angle_shift_deg)?signed(fit.angle_shift_deg)+'°':'无法对照']);
    if(Number.isFinite(fit.rms_mm))metrics.push(['四边偏移均方根',num(fit.rms_mm,2)+' mm']);
  }
  const edgeNames=fixed?['−X 宽度负侧','+X 宽度正侧','−Y 长度负侧','+Y 长度正侧']:['宽度负侧','宽度正侧','长度负侧','长度正侧'];
  b.scan.forEach((e,i)=>{
   if(!rim)overlay+=e.samples.map((p,j)=>dot(p,3.7,e.support[j]?mint:red)).join('');
   const offset=rim?null:fit?.edge_offset_mm?.[i];
   const n=e.support.length;
   metrics.push([edgeNames[i],e.support.filter(Boolean).length+' / '+n+' · 至少 '+Math.ceil(.35*n)+
     (Number.isFinite(offset)?' · '+signed(offset,1)+' mm':''),e.admissible]);
  });
  if(b.dims&&!fit)metrics.push([fixed?'观测宽 × 长':'拟合宽 × 长',boardDimensions(b.dims)]);
  note='白色虚线为初值，绿点有边界支撑，红点支撑不足。未通过的组合仅供诊断。';
  more='<h3>截面证据</h3><p>灰度变化、外侧深度、掩膜退出、深度跳变和内侧材料的权重分别为 45%、19%、16%、12%、8%。有效截面的综合响应须大于 0.13。每侧支撑率至少 35%，五段中至少三段的支撑超过 25%。</p>'+b.scan.map((e,i)=>'<div class="barline"><small>'+edgeNames[i]+'</small>'+e.support.map((ok,j)=>'<i title="截面 '+(j+1)+' · 综合响应 '+e.strength[j]+'" class="'+(ok?'yes':'no')+'"></i>').join('')+'</div>').join('')+'<p>强度用于比较边缘，联合评分包含尺寸惩罚；无效组合会使用负值标记。评分不是概率。</p>'
  if(rim){
    method='由标称尺寸粗定位，沿每条边中央 88% 取 65 个截面。在边线内外各 35 mm 范围每隔 1 mm 核对内侧材料、外侧深度、RGB 边缘和掩膜边界，联合调整中心、转角和宽长。';
    overlay=shape([rim.coarse_quad||b.initial],'white',0,'stroke-dasharray="7 5"',1);
    if(b.quad)overlay+=shape([b.quad],mint,0)+sideLabels(b.quad,w);
    note='白色虚线为初拟合，绿色实线为校正后的板面。';
    metrics[0][0]='初拟合转角';
    metrics[1][0]='初拟合评分';
    more='<details class="remaining"><summary>初拟合 · 每边 49 个截面</summary>'+stats(metrics)+more+'</details>';
    metrics=[...fitDimensions(fit,rim,b.template_fit||g.template_fit),
      ['中心移动',Number.isFinite(rim.center_shift_mm)?num(rim.center_shift_mm,2)+' mm':'—'],
      ['转角变化',signed(rim.angle_shift_deg)+'°']];
    if(Number.isFinite(fit?.rms_mm))metrics.push(['四边偏移均方根',num(fit.rms_mm,2)+' mm']);
    if(!registration)more='<p>尺寸约束允许小幅调整。位姿和参考点使用校正后的拟合框，实测边间距用于核对尺寸。</p>'+more;
  }else if(fixed){
    if(fit&&b.quad)overlay+=sideLabels(b.quad,w);
    note='白虚线为初始估计。'+(fit&&b.quad?'绿框为固定尺寸的板面。':'')+'绿点有边界支撑，红点支撑不足。';
    more='<h3>如何核对四条边</h3><p>沿各边中央的 78% 区域取样，每隔 2 mm 检查一次。转角在 −6° 至 +6° 之间每 0.5° 尝试一次。初选对边时，转角校正前的间距要求为标称宽度的 90% 至 107%、标称长度的 91.5% 至 107%，对边离初始中心的距离之差最多 78 mm。每组对边通过加权最小二乘求出一个中心坐标，支撑率较高的边权重更大。'+
      (fit?'观测宽度来自 −X 与 +X 两侧的实际间距，长度来自 −Y 与 +Y。边偏移为正表示观测线在模型外侧，负值表示在内侧。中心移动和转角变化与同次扫描中未固定尺寸的结果对照。若后者未通过四边检查，则显示“无法对照”。四边偏移均方根仅反映观测与模型的一致程度，没有单独的拒绝门槛。':'四边证据未能确认模型时，不会仅靠已知尺寸补出有效位姿。')+'</p>'+more;
  }
  if(registration){
    const d=registration, applied=d.decision==='applied';
    method='从原始点云提取板面轮廓，结合 RGB 边缘平移和旋转 340 × 390 mm 模板。每三个截面留出一个，用于复核。';
    overlay=applied&&d.before_quad?shape([d.before_quad],'#ffbb39',0,'stroke-dasharray="6 4"',1.4):'';
    if(b.quad)overlay+=shape([b.quad],mint,0)+sideLabels(b.quad,w);
    note=applied&&d.before_quad?'橙色虚线为原拟合，绿色为配准后的板面。':'绿色为保留的板面。';
    const details=[['原观测边间距',contourFit.dimensions(d.before_observed_mm)],
      ['输出所用观测边间距',contourFit.dimensions(g.measured_width_length_mm)]];
    const dimensions='<details class="remaining"><summary>尺寸与初拟合</summary>'+stats(details)+more+'</details>';
    more='<p>箭头左侧是原拟合，右侧是试算值。留出点到最近框边的距离越小，轮廓越贴合。P90 表示九成距离不超过此值。</p>'+
      '<details class="remaining"><summary>轮廓点与配准方法</summary><p>沿板面截面寻找从连续板面向高处或低处的变化。附近有方向一致的 Canny 边缘时，提高该点的权重。反复匹配最近矩形边，用刚性 Procrustes 更新位置和角度。用五组初值检查稳定性，再用原图中沿 A、B 边分布的平行边缘校正位置及角度。每边在原图上抽查 65 个位置，未找到平行边缘计 16 px。距边向内 8 mm 处的缺测点、低于板面超过 15 mm 的点均不得增加。</p><p>复核点中位距离须改善至少 0.25 mm 且不超过 3.5 mm。P90 不超过 8 mm 且最多增加 0.5 mm，每条边的中位距离不超过 5 mm。点云实测跨度和模板尺寸分别记录。</p></details>'+
      dimensions;
    metrics=contourFit.metrics(d,g);
    if(!Number.isInteger(d.fit_count)){
      method=contourFit.why(d)+'。保留前一轮的板面框和参考点状态。';
      more=dimensions;
    }
    if(b.contour_points?.length||b.contour_holdout?.length){
      overlay+=contourFit.samples(b);
      note+=' 白点参与拟合，紫点留作复核。';
    }
  }
 }else if(k===7){
  method='在拟合箱面布置 39 × 49 个采样点，检查掩膜归属、板面内点和材料连续性。额外检查离群深度与宽长比例。';
  if(fit)method='在模型框内布置 39 × 49 个采样点，检查实测点云能否支撑这块板面。宽度偏差和长宽比使用第 7 步的观测间距计算。';
  overlay=shape([b.depth_quad||b.quad],'white',.03)+b.grid_xy.map((row,i)=>row.map((p,j)=>dot(p,4,['#a7afb9',red,mint][b.grid[i][j]])).join('')).join('');
  note='绿点为板面，红点为异常，灰点为缺测。';
  metrics=[check('掩膜归属',b.owned,.84),check('平面内点',b.on,.43),check('材料覆盖',b.material,.67),check('最弱分段',Math.min(...b.sections),.36),check('异常深度',b.mixed,.09,true),check('宽度偏差',Math.abs(b.dims[0]-340)/340,.065,true),['长宽比',num(b.dims[1]/b.dims[0],3)+' · 至少 1.06',b.dims[1]>=1.06*b.dims[0]]];
  if(fit||rim)metrics.unshift(...fitDimensions(fit,rim,b.template_fit||g.template_fit));
  if(b.fit_disagreement?.alternate_quad){
    overlay+=shape([b.fit_disagreement.alternate_quad],amber,0,'stroke-dasharray="6 4"',1.3);
    note='白框为首次拟合，橙色虚线为板面复查。两次拟合有冲突，不发布位姿和参考点。';
  }
  more='<p>板面内点到平面的距离小于 10 mm。材料允许 −12 到 +38 mm 的起伏，超过 +42 mm 或低于 −35 mm 计入异常深度。表格列出本阶段可复算指标，实际拒绝以首个触发的判定为准。</p>'
  if(b.board_guard){
    const d=b.board_guard,report=guardEvidence(d);
    method+=' 核对截断箱的宽轴方向，检查板面是否延伸到框外。';
    if(report.blocked.length){
      overlay+=guardMarks(d,b.quad);
      note+=' 红线标出框外仍有连续板面的边，数字为延伸截面数与采样总数。';
    }
    metrics.unshift(['掩膜触及画面边缘',d.touches_border?'是':'否'],
      ['首次拟合位姿',d.first_pose?'已确定':'未确定'],...rowMetrics(report.rows));
    more='<h3>截断与边界复核</h3><p>'+esc(report.note)+' 若掩膜触及画面边缘，首次未获得位姿且采用了复查框，则还要求初始宽轴与拟合宽轴夹角小于 '+esc(d.axis_limit_deg)+'°。缺测位置不提供延伸证据。</p>'+more;
  }
  if(rim){
    method='在每条边向内 6、10、14 mm 处取点。至少两点的相对高度 < −12 mm 算落空。至少两点属于本箱、在材料高度范围内，且边线 ±3 mm 内有转折，才算支撑。';
    if(detail.result.version===50)method='沿四边向内 6、10、14 mm 取点。至少两点低于箱面 12 mm 以上算落空。有效支撑需有内侧材料，并得到图像边缘或点云转折的确认。';
    if(detail.result.version===53)method='每条边检查 65 个截面。沿框向内 6、10、14 mm 取点，至少两点低于箱面超过 12 mm 算落空。RGB 只能辅助确认有实测材料支撑的边。';
    if(detail.result.version>=54)method='沿拟合框每边取 65 个截面。先确认内侧材料及点云转折，点云支撑不足的边可用 RGB 辅助复核。向内 6、10、14 mm 处至少两点低于箱面超过 12 mm 算落空。';
    const edgeMarks=boundaryMarks(rim,b.quad,['drop','support']);
    overlay+=edgeMarks;
    if(edgeMarks)note+=' 红线标出未通过的边。';
    const unknown=rim.edges.flatMap((e,i)=>e.unknown>0?[[guardEdges[i]+' 深度不足',pct(e.unknown)]]:[]);
    more='<details class="remaining"><summary>板面材料、尺寸与框外延伸</summary>'+stats(metrics)+more+'</details>';
    metrics=[...rowMetrics([...boundaryRows(rim,'support'),...boundaryRows(rim,'drop')]),...unknown];
    const confirmed=b.template_fit?.native_confirmed;
    if(confirmed){
      confirmed.forEach((n,i)=>metrics.push([guardEdges[i]+' 原始点云转折',n+'/65 个截面']));
      more+='<p>沿最终四边各取 65 个截面。实测转折距边线不超过 4 mm 才计入原始点云转折数。支撑率还要检查边内的材料与掩膜归属。</p>';
    }

  }
  const depth=b.depth_check||g.depth_check;
  if(depth){
    method='按原始 PLY 统计拟合板面的缺测面积和最大连片缺测面积。沿每条边向内 6、10、14 mm 取样，至少两点缺测记为一个缺测截面。任一占比达到上限即拒绝。';
    if(a.reason!=='incomplete_depth_coverage')metrics.unshift(...rowMetrics(depthEvidence(depth).rows));
    const lost=depthMarks(depth,b.depth_run);
    if(lost){
      overlay+=lost;
      note+=' 红线标出最长连续缺测段。';
    }
  }
 }else if(k===8){
  method='按联合评分从高到低检查箱面重叠，随后检查箱面前方高于 45 mm 的连续遮挡。低分冲突框或被遮挡的箱面停止输出。';
  for(const [name,other] of Object.entries(u.boxes))if(other.quad&&(other.overlap||name===a.instance_id))overlay+=shape([other.quad],name===a.instance_id?(projected?amber:mint):'#ddd',.07);
  if(detail.result.version>=38)method='先检查箱面前方高于 45 mm 的连续遮挡。通过后按四边联合评分排序，排除与已保留箱面重叠过多的候选。';
  metrics=b.overlap?[check('与已保留箱面重叠',b.overlap[0],.025,true),['最大重叠对象',b.overlap[0]>0&&b.overlap[1]?'#'+b.overlap[1].slice(4):'无']]:[['相邻冲突检查','遮挡未通过，跳过']];
  const areaPct=v=>v>0&&v<.0001?'&lt; 0.01%':num(v*100,2)+'%';
  if(b.foreground!=null)metrics.push(['前景占外框',fixed?areaPct(b.foreground):pct(b.foreground)],
    ['连通域检查',b.occlusion!=null?'已执行':fixed?'无测量记录':'前景低于 0.3%，跳过']);
  const review=b.occlusion_review||g.occlusion_review;
  if(review){
    const pass=review.kind==='neighbor_step';
    const main=review.regions.find(r=>r.reason==='separated_projection')||review.regions.find(r=>r.reason!=='neighbor_step')||review.regions[0];
    method='先找高出箱面 45 mm 的连续区域，再核对邻箱顶面、侧面和两侧板面。只有确认为高差过渡的窄带才从遮挡面积中扣除。';
    note='绿色为所选箱面，橙色为已排除的高差过渡，红色为保留的遮挡。单帧点云无法确认实际接触或受力。';
    if(projected){
      method='核对高位邻箱顶面、三维分离量、外扩范围内的前景和被挡边的材料支撑。视角遮挡仍在，本步只允许保留位姿。';
      note='黄色为仅有位姿的箱面，红色为仍然保留的视角遮挡。无法确认夹具净空。';
    }
    const shown=new Set();
    for(const part of review.regions){
      if(part.paths)overlay+=shape(part.paths,part.reason==='neighbor_step'?amber:red,.48,'',.85);
      for(const key of [a.instance_id,part.neighbor]){
        const q=u.boxes[key]?.quad;
        if(!q||shown.has(key))continue;
        const [x,y]=[0,1].map(i=>q.reduce((s,p)=>s+p[i],0)/4);
        overlay+='<text x="'+x+'" y="'+y+'" font-size="'+(w/48)+'" paint-order="stroke" stroke="#202020" stroke-width="5" fill="white" text-anchor="middle">#'+esc(key.slice(4))+'</text>';
        shown.add(key);
      }
    }
    const format=x=>num(100*x,2)+'%';
    const area=[['原始最大连续遮挡',format(review.raw_ratio)],['复核后最大连续遮挡',format(review.remaining_ratio)+' · 上限 '+format(review.limit),pass]];
    if(review.peer_projection_overlap!=null){
      area.push(['已确认分离的邻箱投影重叠',areaPct(review.peer_projection_overlap)]);
      metrics[0]=check('其他箱面最大重叠',b.overlap?.[0]??0,.025,true);
    }
    if(main.model_inside_points!=null){
      area.push(['最大区实测前景点',fmt(main.raw_points)+' 个'],
        ['垂直俯视 · 模型内',fmt(main.model_inside_points)+' 个'],
        ['垂直俯视 · 模型外',fmt(main.model_outside_points)+' 个']);
    }
    if(main.height_step_mm!=null)area.push(['邻箱 #'+main.neighbor.slice(4)+' 相对高度',num(main.height_step_mm)+' mm']);
    if(main.top_support!=null)area.push(['邻箱顶面吻合比例',pct(main.top_support)+' · 超过 50%']);
    if(main.footprint_relation){
      const rel={separate:'分离 · 视角遮挡',overlap_risk:'重叠 · 压箱风险',undetermined:'无法确认'};
      area.push(['板面投到同一平面',rel[main.footprint_relation]]);
      area.push(['实测轮廓分离量',num(main.separation_mm)+' mm'],[main.model_separation_mm!=null?'拟合轮廓分离量':'标称轮廓分离量',num(main.model_separation_mm??main.nominal_separation_mm)+' mm'],['高度与倾斜容差','±'+num(main.separation_margin_mm)+' mm']);
    }else{
      area.push(check('沿边覆盖',main.span,.50));
      area.push(['向内伸入 P95',num(main.inward_p95_mm)+' mm · 上限 '+num(main.band_mm)+' mm',main.inward_p95_mm<=main.band_mm]);
      if(main.reason==='wide_or_displaced')area.push(['窄带宽度 P95 − P5',num(main.spread_mm)+' mm · 上限 '+num(main.band_mm)+' mm',main.spread_mm<=main.band_mm]);
    }
    if(main.outside_ratio!=null){
      area.push(check('两框外点占比',main.outside_ratio,.95),['边界外扩',num(main.margin_mm)+' mm'],
        ['框内最大连续前景',areaPct(main.core_ratio)+' · 上限 1.20%',main.core_ratio<=.012],
        check('被挡边材料支撑',main.board_support,.72));
    }
    if(main.side_support!=null)area.push(check('侧面点支持',main.side_support,.65));
    if(main.transition_sections!=null)area.push(['有高差的分段',main.transition_sections+' / 5 · 至少 4 段',main.transition_sections>=4]);
    if(main.paired_support!=null)area.push(check('双侧板面支持',main.paired_support,.72));
    const modelGap=main.model_gap_mm??main.nominal_gap_mm;
    if(modelGap!=null)area.push([main.model_gap_mm!=null?'拟合轮廓间距':'标称轮廓间距',num(modelGap)+' mm · 下限 0 mm',modelGap>=0]);
    if(main.fitted_gap_mm!=null)area.push([main.model_gap_mm!=null?'实测轮廓间距':'拟合轮廓间距',num(main.fitted_gap_mm)+' mm · 下限 −'+num(main.band_mm/2)+' mm',main.fitted_gap_mm>=-main.band_mm/2]);
    const rest=review.regions.filter(p=>p!==main&&p.outside_ratio!=null);
    for(const part of rest){
      area.push(['其他区域 · 邻箱 #'+part.neighbor.slice(4),format(part.fraction)],check('两框外点占比',part.outside_ratio,.95),
        ['框内最大连续前景',areaPct(part.core_ratio)+' · 上限 1.20%',part.core_ratio<=.012],
        check('被挡边材料支撑',part.board_support,.72));
    }
    metrics=area.concat(metrics);
    more='<h3>遮挡来源</h3>'+review.regions.map(part=>'<p>'+format(part.fraction)+' · '+fmt(part.area_px)+' 像素，'+esc(occlusionExplanation(part))+'</p>').join('')+
      '<p>面积分母为内缩后的箱面，共 '+fmt(review.area_px)+' 像素。'+(main.footprint_relation?'分离量按两块板面的分离轴计算。尺寸和朝向可靠时，两项都超过正容差才判分离，都低于负容差才标记重叠风险。容差包含 12 mm 余量和根据标称高度估算的倾斜偏移。':'向内伸入量为负表示点在板面边缘外侧。轮廓间距为负表示拟合轮廓有交叠。')+'这些值不能用于确认夹具净空。</p>';
    if(main.model_inside_points!=null){
      more+='<p>将实测前景点沿板面法向投到本箱平面，再检查是否落入'+(rim?'校正后的拟合框':' 340 × 390 mm 的模型轮廓')+'。这里按点计数，最大连续遮挡按图像像素计数。闭运算连接的小断点没有增加实测点。</p>';
    }
    if(main.outside_ratio!=null){
      more+='<p>仅当超过一半的遮挡点与高位邻箱顶面吻合，且观测和'+(main.model_separation_mm!=null?'拟合':'标称')+'轮廓均有充分的三维分离量，才做这项复核。'+(rim&&main.model_separation_mm==null?'随后比较拟合框与实测轮廓。':'')+'两框均外扩 '+num(main.margin_mm)+' mm，至少 95% 的该区域实测前景点需同时处于两框外，留在外扩范围内的最大连续前景不得超过 1.2%。沿被挡边取 25 个位置，向内 20、30、40 mm 三点中至少两点有本箱材料才算支撑，至少 72% 的位置需满足。与已确认分离的邻箱投影重叠另计。</p>';
    }
  }else{
    if(b.occlusion!=null)metrics.push(fixed?['最大连续遮挡占比',areaPct(b.occlusion)+' · 上限 1.20%',b.occlusion<=.012]:check('最大连续遮挡占比',b.occlusion,.012,true));
    note='绿色为当前拟合面，灰白色为进入相邻冲突检查的其他箱面。';
    if(fixed)more='<p>前景占比统计高出拟合面 45 mm 以上的实测点，分母为图像外接框面积。连续遮挡占比使用内缩后的模型板面面积作为分母。即使前景占比低于 0.3%，也检查最大的连续区域。</p>';
  }
 }else if(k===9){
  const q=g.body_corners,p=g.pose_6d;
  const flex=detail.result.version>=54,endProbes=flex?g.fitted_end_probes:g.nominal_end_probes;
  overlay=shape([q],g.valid_grasp_reference?mint:amber,.05)+geometry(q,(g.grasp_references||[]).map(v=>v.pixel),g.valid_grasp_reference)+axes(g,false,b,1);
  method='以可见板面中心为原点，X 沿宽边，Y 沿长边，Z 朝相机。复核两端材料和实际宽边支撑，只有全部通过才发布两个参考中点。';
  metrics=[['相机 X / Y / Z · mm',sep([p.x,p.y,p.z])],['Rx / Ry / Rz · °',sep([p.rx,p.ry,p.rz])],
    ...(flex?rowMetrics(flexSizeRows(g)):[check('宽度偏差',Math.abs(b.dims[0]-340)/340,.05,true),check('长度偏差',Math.abs(b.dims[1]-390)/390,.05,true)]),
    sideCheck(flex?'拟合端部':'标称端部',endProbes[0].backing,endProbes[1].backing,.55),
    sideCheck('中点内侧',g.observed_width_edge_centers[0].backing,g.observed_width_edge_centers[1].backing,.60),
    sideCheck('宽边截面',g.edge_support[0],g.edge_support[2],.50)];
  if(fit){
    method='模型板面中心为原点，X 沿宽边，Y 沿长边，Z 朝相机。复核观测尺寸、两端材料和宽边截面支撑，通过后才给出 A、B 两条宽边的中点。';
    if(!flex||projected)metrics.splice(2,0,...fitDimensions(fit,rim,b.template_fit||g.template_fit));
  }
  if(projected){
    method='本箱通过三维分离复核，只发布位姿。投影中的遮挡依然存在，A/B 参考点不予输出。';
    metrics=metrics.slice(0,fit?(rim?5:4):2).concat([['抓取参考点','不输出']]);
  }
  poseRows.push(...metrics.slice(0,2));
  g.grasp_references.forEach((z,i)=>{
    const point=['参考点 '+['A','B'][i]+' · mm',sep(z.camera_mm)];
    poseRows.push(point);
    metrics.push(point);
  });
  note='绕法线有 180° 对称。A、B 仅标记通过复核的宽边参考点。旋转顺序 Rz × Ry × Rx，当前仅供视觉参考。';
  if(rim&&!projected){
    method='沿四边向内 2、4、6、8 mm 取点。至少两点的相对高度 > 45 mm 算遮挡。复核每条边的最长连续遮挡占比和 A、B 两侧支撑。';
    const ref=referenceEvidence(rim);
    if(ref)method='每条边复核 65 个截面的支撑、落空、连续遮挡和边线冲突。四边都通过，才输出 A、B 参考点。';
    metrics.splice(2,0,...rowMetrics([...(ref?.overview||[]),...boundaryRows(rim,'occlusion')]));
    note='原点为拟合板面中心，X 沿宽边，Y 沿长边，Z 朝相机。绕法线有 180° 对称。';
    if(g.failure_reason==='rim_occlusion'){
      overlay+=boundaryMarks(rim,q,['occlusion']);
      note='橙色粗线标出遮挡超限的边。本箱仅保留位姿。';
    }else if(g.failure_reason==='rim_reference_unconfirmed'){
      overlay+=markBlockedSides(q,ref?.blocked);
      note='橙色粗线标出未通过参考点复核的边。';
    }
  }
  if(registration){
    metrics.unshift(['板面配准',contourFit.short(registration)]);
    note+=' 青色点按掩膜和输出框筛选，框外的点保持灰色。';
  }
  more=(rim&&!projected&&Number.isFinite(rim.ref_min_support)?'<p>向内 2、4、6、8 mm 处至少两点的相对高度 &gt; 45 mm 算遮挡，取最长连续遮挡段占比。</p>':'')+
    (projected?'':'<p>两侧分开核验。'+(flex?'拟合端部':'标称端部')+'向内 4 至 24 mm、距平面不超过 10 mm 才计入支撑。中点附近向内 4 至 20 mm、距平面不超过 9 mm 才计入支撑。宽边截面支撑取第 '+(rim?'8 步的复核结果':'7 步两条宽边的记录')+'。</p>')+
    '<h3>相机系齐次变换矩阵</h3><pre>'+g.transformation_matrix.map(row=>sep(row,5)).join('\n')+'</pre>';
  const profile=g.reference_depth||b.reference_depth;
  if(profile){
    const depth=templateDepthEvidence(profile);
    const blocked=g.failure_reason==='template_reference_drop';
    const n=profile.samples;
    const passCount=Math.floor(n*profile.limit);
    const combined=Array.isArray(profile.bad_run);
    const explain='沿 A、B 边中央 88% 各取 '+n+' 个位置，向内 8 mm 读取原始 XYZ。低于板面超过 15 mm 计为低点。'+
      (combined?'低点和缺测合并计算，每边最多连续 '+passCount+' 个无支撑点。':'每边最多允许连续 '+passCount+' 个低点。');
    if(blocked){
      method=explain;
      overlay+=markBlockedSides(q,depth.blocked,'#ff5147');
      note='红线为'+(combined?'连续无支撑':'连续低点')+'占比超限的边。仅显示位姿。';
    }else{
      metrics.splice(2,0,...rowMetrics(depth.rows));
      more='<p>'+esc(explain)+'</p><p>'+esc(depth.note)+'</p>'+more;
    }
  }
  if(flex&&!projected){
    const points=g.grasp_references;
    if(points?.length===2){
      const [a,b]=points.map(pt=>pt.camera_mm);
      const distance=Math.hypot(...a.map((v,i)=>v-b[i]));
      const gap=['A、B 三维间距',num(distance,2)+' mm'];
      metrics.splice(2,0,gap);
      poseRows.push(gap);
    }
    more='<p>拟合尺寸与 XYZ 复核尺寸均须落在标称值的 ±5% 内。A、B 为两条拟合宽边的中点，两点间距对应拟合长度。</p>'+more;
  }
 }else{
  overlay=shape([g.body_corners],'#fff',0)+geometry(g.body_corners,g.grasp_references.map(v=>v.pixel),g.valid_grasp_reference);
  method='取掩膜与拟合箱面的交集，保留尺寸范围内、相对箱面高度为 −12 至 +38 mm 的有效实测点。排除多实例争用的点，记录原始像素索引和实例编号。';
  metrics=[['保留点相对高度','−12 至 +38 mm'],['归属要求','掩膜与箱面内，且归属唯一'],['掩膜内有效点',fmt(b.known)],['本箱导出点',fmt(g.points)],['全帧导出点',fmt(detail.result.cloud_points)],['箱面实例',current.poses],['参考点对',current.refs],['机械臂执行','关闭']];
  note='白框标出所选箱面。';
  exports='<a href="'+link('instances.ply')+'">下载分割点云</a><a href="'+link('result.json')+'">下载本帧结果</a>';
 }
 if(!direct&&b?.rescan && (k===5||k===6)){
   const first=reasons[b.rescan.initial_reason]?.[0]||b.rescan.initial_reason;
   if(b.rescan.accepted){
     if(k===5)method='将掩膜内距平面小于 10 mm 的实测点投到板面，去掉两端各 0.5% 的极端投影，比较 30 个方向，选取面积最小的初始矩形。';
     if(k===6)method+=' 复查时加入内侧材料连续性、外侧高差和掩膜边界。向相机凸起的相邻箱面也能提供边缘证据。';
   }
   metrics.unshift(['首次拟合',esc(first)],['板面复查',b.rescan.accepted?'采用复查结果':'保留首次结果']);
   const other=b.rescan.discarded?.measurements;
   if(k===5&&other?.seed_size){
     const label=b.rescan.accepted?'首次轮廓':'板面复查';
     more='<details class="remaining"><summary>对照未采用的'+label+'尺寸与门槛</summary>'+
       stats(rowMetrics(seedChecks(other)))+'</details>'+more;
     if(b.seed_limits_mm&&other.seed_limits_mm&&other.seed_limits_mm[1][1]!==b.seed_limits_mm[1][1])
       more+='<p>首次轮廓可能包含突出结构，因此给长度留出较大余量。复查取贴近板面的点，长度范围更窄。两次都只筛选初值。</p>';
   }
   if(k===6&&b.rescan.accepted)more='<p>下列权重用于初始响应。复查另在内侧 4–20 mm 核查材料，在外侧 4–16 mm 比较有效深度。缺测点不计作高度台阶。</p>'+more;
 }
 $('method').textContent=purpose(k,recovery,g);
 $('paper').style.setProperty('--stepRatio',String(w/h));
 const showSections=detail.result.version>=56&&k===5&&b?.section_lines?.length;
 $('contourToggle').hidden=!((direct||(k===6&&registration))&&(showSections||b?.contour_points?.length||b?.contour_holdout?.length));
 $('contourToggle').dataset.label=showSections?'截面与点':'轮廓点';
 $('contourToggle').textContent=(document.documentElement.classList.contains('hideContourSamples')?'显示':'隐藏')+$('contourToggle').dataset.label;
 $('visual').style.aspectRatio=w+' / '+h;
 stepCloud.update({k,a,t,b,g,recovery,direct,overlay,cloudMarks:overlay,rgbNote:note});
 let end='';

 if(examiningRaw&&k===2){
   end=ruleCard('移除 #'+id(t)+' · '+reasons[t.decision.reason][0],maskRules(t,reg,detail.result.min_pair_fill));
   if(t.decision_source==='verified_replay')end+='<p class="replaySource">缺失的测量值由 SAM3 复算补充，已核对原始轮廓、分数和判定。</p>';
 }else if(a&&(rejected||(k===9&&a.state===1))){
   end=candidateCard(a,b,reg)+rescanCard(b,reg);
 }else if(k===8&&projected){
   end='<p class="projectionNote">两个箱面在三维中分开。视角遮挡仍在，仅保留位姿，不输出 A/B。</p>';
 }else if(k===8&&g?.occlusion_review?.kind==='neighbor_step'){
   end='<div class="kept">'+esc(occlusionExplanation(g.occlusion_review.regions[0]))+'</div>';
 }else if(recovery){
   const r=g.recovery;
   const areas=[['父掩膜面积',fmt(r.before_pixels)+' px²']];
   if(r.method!=='parent_recheck')areas.push([r.method==='child_recheck'?'内框面积':'恢复后',fmt(r.after_pixels)+' px²']);
   end='<div class="kept">'+esc(recovery.label)+'</div>'+stats(areas);
 }else if(k===2&&t){
   end='<div class="kept">#'+id(t)+' 通过实例消歧，进入三维检查。</div>';
 }
 if(k===9&&projected)end+='<button id="backOcclusion" class="linkStep">查看第 9 步遮挡复核 '+icon('diagonal',15)+'</button>';
 if(k===2&&t?.pair_check){
   const check=passedPairCheck(t);
   end+=recovery?'<details class="retry"><summary>原始掩膜填充检查</summary>'+check+'</details>':check;
 }
 // Keep unsuccessful checks and the resulting pose visible without the long audit.
 const decision=rejected||(k===9&&a?.state===1)||(k===8&&projected);
 const essential=!!(decision&&end)||poseRows.length>0;
 $('paper').classList.toggle('hasResult',essential);
 $('stepExports').hidden=!exports;
 $('stepExports').innerHTML=exports;
 const fullTitle=k===2?'<h3 class="frameSummary">本帧掩膜统计</h3>':'';
 $('readings').innerHTML=end+
    (poseRows.length?'<div class="poseSummary">'+stats(poseRows)+'</div>':'')+
    '<div class="measureDetails">'+fullTitle+stats(metrics)+'</div>';
 $('more').innerHTML='<h3>计算方法</h3><p>'+esc(method)+'</p>'+more;
 showMeasurements(false);
 if($('backOcclusion'))$('backOcclusion').onclick=()=>go(8);
 if(examiningRaw){
   if(!$('chooseBox').querySelector('[data-removed]')){
     const entry=new Option('#'+id(t)+'　消歧移除',rawId,true,true);
     entry.dataset.removed='1';
     $('chooseBox').add(entry);
   }
   $('chooseBox').disabled=!records.length;
 }
 if($('rawPick'))$('rawPick').onchange=e=>{
   $('chooseBox').querySelector('[data-removed]')?.remove();
   rawId=e.target.value;
   if(records.some(v=>v.instance_id===rawId))$('chooseBox').value=rawId;
   update();
 };
 $('paper').scrollTop=0;
 if($('walkthrough').open)$('steps').querySelector('.here')?.scrollIntoView({block:'nearest',inline:'nearest'})
}
function go(k){
 const a=records.find(v=>v.instance_id===$('chooseBox').value);
 const removed=detail.trace.find(v=>v.instance_id===rawId)?.decision;
 which=Math.max(0,Math.min(k,a&&!removed?(failedStep(a)??10):2));update()
}
$('walk').onclick=()=>openAnalysis();
function open(start,raw){
 if(!detail)return;
 $('walkName').textContent=current.name;
 $('chooseBox').replaceChildren(...records.map(a=>new Option('#'+id(a)+'　'+labels[a.state],a.instance_id)));
 if(focus)$('chooseBox').value=focus.instance_id;
 $('chooseBox').disabled=!records.length;
 if(raw&&records.some(r=>r.instance_id===raw))$('chooseBox').value=raw;
 rawId=raw||$('chooseBox').value;
 $('walkthrough').showModal();
 go(start)
};
$('chooseBox').onchange=e=>{rawId=e.target.value;$('chooseBox').querySelector('[data-removed]')?.remove();go(which)};
$('steps').onclick=e=>{const b=e.target.closest('[data-j]');if(b)go(+b.dataset.j)};
$('backStep').onclick=()=>go(which-1);
$('forwardStep').onclick=()=>{if($('forwardStep').textContent==='完成')$('walkthrough').close();else go(which+1)};
$('exitWalk').onclick=()=>$('walkthrough').close();
$('walkthrough').onclose=()=>{
  stepCloud.close();
  const key=$('chooseBox').value;
  if(key&&key!==focus?.instance_id)selectBox(key.slice(4),true);
};
$('walkthrough').onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();go(which+(e.key==='ArrowLeft'?-1:1))}}
return {open};
})();



