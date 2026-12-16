'use strict';

// The decision code is authoritative. Only explain the branch that actually ran.
function maskRules(t, reg, pairFill=.79) {
  const d = t?.decision;
  if (!d) return null;
  const [h,w] = reg.working_shape;
  const pixels = h*w;
  const {rows,check,rate,interval} = decisionRows();
  const confidence = () => rate('SAM3 置信度',t.confidence,'≥',65);
  const minimum = Math.max(160, .004*pixels);
  const areaNote = '下限取 160 px² 与整幅图面积的 0.4% 中较大者。';
  let summary, note='';
  switch(d.reason){
    case 'small_bounds':
      check('外接框面积',d.area,'≥',Math.ceil(d.minimum ?? minimum),' px²',0);
      summary='候选的外接框太小，无法进入轮廓检查。';
      note=areaNote;
      break;
    case 'mask_area':
      interval('掩膜像素数',d.area ?? Math.round(d.fraction*pixels),
               Math.ceil(minimum),Math.floor(.8*pixels),' px²');
      summary=d.fraction>.8?'该掩膜覆盖了大半个画面，超过单箱允许范围。':'掩膜内的实际像素太少。';
      note=areaNote+'上限为整幅图面积的 80%。';
      break;
    case 'fragmented':
      rate('最大轮廓占比',d.largest,'≥',68);
      confidence();
      check('外轮廓数量',d.components,'≥',2,' 个',0);
      summary='最大一片不能单独代表箱面，剩余部分也不满足两片合并检查的条件。';
      note='最大轮廓占比低于 68% 时，只有置信度 ≥ 65% 且至少有两个外轮廓，才继续检查最大的两片。';
      break;
    case 'scattered':
      rate('两大轮廓合计占比',d.largest_two,'≥',93);
      summary='掩膜分散在多处，最大的两片合起来仍不足以代表整个候选。';
      note='两大轮廓合计占比 = 两个最大外轮廓的面积之和 ÷ 掩膜像素数。';
      break;
    case 'loose_parts':
      rate('共同外框填充率',d.fill,'≥',(t.pair_check?.threshold ?? pairFill)*100);
      rate('两大轮廓合计占比',d.largest_two,'≥',93);
      confidence();
      summary='掩膜主要集中在两大片上，但共同外框内的留白超过本版允许范围。系统无法确认它们属于同一块完整箱面。';
      if(Number.isFinite(d.rect_area)){
        const area=d.area.toLocaleString('zh-CN');
        const rectangle=d.rect_area.toLocaleString('zh-CN',{maximumFractionDigits:2});
        note='两大轮廓合计占比衡量掩膜有多集中。填充率衡量共同外框被覆盖了多少，按掩膜像素数除以最小旋转矩形面积计算。'+
          area+' ÷ '+rectangle+' ≈ '+(100*d.fill).toFixed(2)+'%。';
        if(Number.isFinite(d.largest))note+=' 最大一片占 '+(100*d.largest).toFixed(2)+'%，低于 68%，因此转入两片检查。';
      }else note='填充率 = 全部掩膜像素数 ÷ 两个最大轮廓的共同旋转外框面积。';
      break;
    case 'elongated':
      check('短边长度',d.short,'≥',8,' px');
      check('短边 ÷ 长边',d.short/d.long,'≥',.34,'',3);
      summary='候选过窄或过长，更像局部条带，无法作为完整箱面。';
      note='按能包住轮廓的最小旋转矩形计算。两项都需达标。';
      break;
    case 'low_fill':
      rate('轮廓填充率',d.fill,'≥',45);
      summary='边界不够完整，轮廓只占外接矩形的一小部分。';
      note='轮廓填充率 = 参与检查的外轮廓面积 ÷ 最小旋转矩形面积。';
      break;
    case 'weak_mask':
      confidence();
      rate('掩膜占整图比例',d.fraction,'≥',1.7);
      rate('轮廓填充率',d.fill,'≥',66);
      summary='模型分数低于 65%，候选的面积或矩形完整度未达到补充要求。';
      note='置信度低于 65% 时，后两项必须同时达标。';
      break;
    case 'weak_fill':
      rate('SAM3 置信度',t.confidence,'≥',75);
      rate('轮廓填充率',d.fill,'≥',60);
      summary='模型分数低于 75%，外轮廓也不够接近矩形。';
      note='这一关只在置信度低于 75% 时要求轮廓填充率达到 60%。';
      break;
    case 'merged':
      check('独立子候选',d.children?.length,'<',2,' 个',0);
      rate('子候选联合覆盖',d.coverage,'<',65);
      summary='子候选 '+d.children.map(box).join('、')+' 已覆盖了大部分区域，大框可能把多个木箱合在一起。';
      note='两项同时越界才移除大框。每个子候选至少有 88% 落在大框内，联合覆盖会扣除重叠。';
      break;
    case 'overlap':
      rate('重叠比例',d.overlap,'≤',30);
      summary='与 '+box(d.winner)+' 重叠过多，系统优先保留了 '+box(d.winner)+'。';
      note='重叠比例 = 交集像素数 ÷ 较小掩膜的像素数。优先级综合考虑模型分数、形状和面积。';
      if(Number.isFinite(d.priority))note+=' 本候选优先级 '+d.priority.toFixed(3)+'，保留候选 '+d.winner_priority.toFixed(3)+'。';
      break;
    default:return null;
  }
  return {summary,rows,note};
}

function ruleCard(title, data, kind='reject') {
  if(!data)return '';
  const rows=data.rows.slice().sort((a,b)=>Number(a.pass!==false)-Number(b.pass!==false));
  const cells=rows.map(row=>{
    const state=row.pass===false?'miss':row.pass?'met':'absent';
    return '<tr class="'+state+'"><th scope="row">'+esc(row.name)+'</th><td>'+esc(row.value)+'</td>'+
      '<td>'+esc(row.limit)+'</td><td>'+esc(row.gap)+'</td></tr>';
  }).join('');
  const missing=rows.some(row=>row.pass==null);
  return '<section class="ruleCard '+kind+'"><div class="ruleSummary"><strong>'+esc(title)+'</strong>'+
    '<p>'+esc(data.summary)+'</p></div>'+(rows.length?'<table class="ruleRows"><thead><tr><th>检查项</th><th>实测值</th>'+
    '<th>通过标准</th><th>差距</th></tr></thead><tbody>'+cells+'</tbody></table>':'')+
    (data.note?'<p class="ruleNote">'+esc(data.note)+'</p>':'')+
    (missing?'<p class="ruleNote">部分历史测量值缺失，仅展示有记录的数据。</p>':'')+'</section>';
}

function candidateCard(a, b, reg){
  const data=geometryRules(a,b,reg);
  if(!data)return '';
  const label=a.state===1?'参考点未通过':'定位被拒绝';
  const step=decisionStep(a);
  return ruleCard(label+' · 第 '+(step+1)+' 步 · '+stageName(step),data,a.state===1?'review':'reject');
}

function rescanCard(b,reg){
  const retry=b?.rescan;
  if(!retry)return '';
  const first=reasons[retry.initial_reason]?.[0]||retry.initial_reason;
  const text=retry.accepted?'采用复查框继续核验':'复查未通过，沿用首次拟合';
  const snapshot=retry.discarded;
  let data=null;
  if(retry.checks?.length){
    const {rows,check,rate}=decisionRows();
    for(const item of retry.checks){
      if(item.unit==='%')rate(item.name,item.value,item.op,item.threshold*100);
      else check(item.name,item.value,item.op,item.threshold,' '+item.unit);
    }
    data={summary:'第二次拟合未满足额外的几何一致性要求。',rows};
  }else if(snapshot?.reason){
    data=geometryRules({g:snapshot.geometry,reason:snapshot.reason},snapshot.measurements,reg);
  }
  const name=retry.accepted?'首次未通过的检查':'复查未通过的检查';
  const body=data?ruleCard(name,data,'review'):'';
  const title='首次拟合 · '+esc(first)+'。'+text;
  return body?'<details class="retry"><summary>'+title+'</summary>'+body+'</details>':'<p class="note">'+title+'</p>';
}

function passedPairCheck(t) {
  const p=t?.pair_check;
  if(!p || t.decision?.reason==='loose_parts')return '';
  const {rows,rate}=decisionRows();
  rate('共同外框填充率',p.fill,'≥',p.threshold*100);
  rate('两大轮廓合计占比',p.largest_two,'≥',93);
  rate('SAM3 置信度',t.confidence,'≥',65);
  const note='填充率 = '+p.area.toLocaleString('zh-CN')+' ÷ '+
    p.rect_area.toLocaleString('zh-CN',{maximumFractionDigits:2})+' ≈ '+(100*p.fill).toFixed(2)+'%。';
  const summary=p.threshold<.79 && p.fill<.79
    ? '这个掩膜在原 79% 门槛下会被移除。本次允许它继续接受后续检查。'
    : '两大片对共同外框的覆盖达到本批次要求。';
  const card=ruleCard('两片填充检查通过 · #'+id(t),{summary,rows,note},'success');
  return t.decision?'<details class="retry"><summary>查看已通过的两片填充检查</summary>'+card+'</details>':card;
}

function maskGuide(reg,pairFill=.79){
  const pixels=reg.working_shape[0]*reg.working_shape[1];
  const rules=[
    ['面积','外接框和掩膜均须至少 '+Math.ceil(Math.max(160,.004*pixels)).toLocaleString('zh-CN')+' px²，掩膜最多占整图 80%。'],
    ['分离的掩膜','最大轮廓占比低于 68% 时，需有至少两个轮廓，SAM3 置信度 ≥ 65%，前两大轮廓合计占比 ≥ 93%，共同外框填充率 ≥ '+Math.round(100*pairFill)+'%。'],
    ['矩形形状','短边 ≥ 8 px，短边与长边之比 ≥ 0.34，轮廓填充率 ≥ 45%。'],
    ['低分候选','分数低于 75% 时填充率须 ≥ 60%。低于 65% 时进一步要求填充率 ≥ 66%，掩膜占整图 ≥ 1.7%。'],
    ['合并多箱','子候选的面积不超过大框的 80%，置信度至少为大框的一半，至少 88% 的子掩膜被包含。与已选子掩膜的累计重叠不超过自身的 15%。有至少两个独立子候选、扣除重叠后覆盖大框 ≥ 65% 时移除大框。'],
    ['重复候选','交集超过较小掩膜的 30% 时，只保留优先级更高的候选。']
  ];
  return '<p>以下门槛用于筛选候选。达到某一项只代表通过这项检查，还需继续检查其他条件。</p><dl>'+
    rules.map(([label,rule])=>'<dt>'+esc(label)+'</dt><dd>'+esc(rule)+'</dd>').join('')+'</dl>';
}
