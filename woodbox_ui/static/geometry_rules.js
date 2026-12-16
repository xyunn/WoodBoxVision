'use strict';

// Values come from the chosen fit in audit.json and result.json. Round only
// for display, after checking the same inequalities as the metric fitter.
function decisionRows() {
  const rows = [];
  const number = (x, places) => Number(x.toFixed(places)).toString();
  const unavailable = (name, limit) =>
    rows.push({name, value:'未记录', limit, gap:'无法计算', pass:null});

  // Comparison against one side of a range. Keep enough decimals to show
  // which side of the boundary a near-threshold observation actually fell on.
  function check(name, x, op, boundary, unit = '', places = 2, range = '') {
    const lower = op === '≥' || op === '>';
    const strict = op === '>' || op === '<';
    const limit = range || op + ' ' + number(boundary, 6) + unit;
    if (!Number.isFinite(x)) {
      unavailable(name, limit);
      return;
    }
    const difference = lower ? x - boundary : boundary - x;
    const pass = strict ? difference > 0 : difference >= 0;
    const delta = Math.abs(difference);
    const gapUnit = unit === '%' ? ' 个百分点' : unit;
    let digits = places;
    while (digits < 6 && delta && number(x, digits) === number(boundary, digits)) digits++;
    let value = number(x, digits) + unit;
    let gap = '达标';
    if (!pass) {
      if (!delta) gap = '等于边界，须' + (lower ? '更大' : '更小');
      else if (Number(number(delta, digits)) === 0) {
        value = (lower ? '< ' : '> ') + number(boundary, 6) + unit;
        gap = (lower ? '还差' : '超出') + '不足 0.000001' + gapUnit;
      } else {
        gap = (lower ? '还差 ' : '超出 ') + number(delta, digits) + gapUnit;
      }
    }
    rows.push({name, value, limit, gap, pass});
  }

  function interval(name, x, lo, hi, unit, inclusive = true) {
    const limits = inclusive ? number(lo, 6) + ' 至 ' + number(hi, 6) + unit
                             : '> ' + number(lo, 6) + ' 且 < ' + number(hi, 6) + unit;
    if (x > hi || (!inclusive && x === hi)) {
      check(name, x, inclusive ? '≤' : '<', hi, unit, 2, limits);
    } else {
      check(name, x, inclusive ? '≥' : '>', lo, unit, 2, limits);
    }
  }

  function rate(name, x, op, percent) {
    check(name, Number.isFinite(x) ? x * 100 : undefined, op, percent, '%');
  }
  return {rows, check, rate, interval, unavailable};
}

function occlusionExplanation(part) {
  const other=part?.neighbor?'邻箱 #'+part.neighbor.slice(4):'邻箱';
  const messages={
    separated_projection:'前景点与高位'+other+' 的顶面吻合。两块板面在三维中分开，视角遮挡未消除，不能确认夹具净空。',
    neighbor_step:other+' 比当前箱面高。窄带点沿邻箱侧面分布，两边都测到连续板面，按高差过渡处理。',
    neighbor_cover:other+' 的顶面挡住目标区域。实测和'+(part?.model_separation_mm!=null?'拟合':'标称')+'轮廓都显示板面重叠，存在压边或压角风险。',
    neighbor_projection:'遮挡点与高位'+other+' 的顶面吻合，但两块板面投到同一平面后分开。判为视角遮挡，目标边缘仍被挡住，暂不输出位姿。',
    unconfirmed_cover:'遮挡点与高位'+other+' 的顶面吻合，但箱体尺寸、朝向或板面间距证据不足，无法区分视角遮挡与压边。',
    interior:'前景向箱面内部延伸过深，超出了边缘窄带的范围。遮挡物类型未确认。',
    footprint_intrusion:other+' 的板面轮廓沿当前箱面投影后侵入过多，无法排除压边。',
    short_or_corner:'遮挡集中在局部，沿边长度不足一半，无法排除压角。',
    wide_or_displaced:'点云分布过宽或偏离箱边，无法确认为邻箱高差。',
    weak_target:'当前箱面的尺寸或边缘支撑不足，无法可靠判断遮挡来源。',
    no_neighbor:'没有找到位置、方向和高度均能解释这条窄带的已定位邻箱。',
    unconfirmed_side:other+' 侧面附近的点云不足以确认高差过渡。',
    missing_surfaces:'沿边取样时，无法同时确认当前箱面与'+other+' 的板面连续性。',
    ambiguous_neighbor:'多个相邻箱面都可能产生这一遮挡，无法确认来源。',
    flat_or_broken:'沿边检查的五个区域中，高度呈连续变化的区域不足四个。'
  };
  return messages[part?.reason]||'箱面前方有连续的突出区域，遮挡面积超过允许范围。';
}

// Replay each archived measurement with the limits used in that run.
// Older runs did not save the bounds. Only those runs use the legacy envelope.
function seedChecks(b, rules=decisionRows()){
  const bounds=b.seed_limits_mm ?? [[340*.81,340*1.28],[390*.77,390*1.44]];
  ['初始宽度','初始长度'].forEach((name,i)=>{
    rules.interval(name,b.seed_size?.[i],bounds[i][0],bounds[i][1],' mm',false);
  });
  if(b.span_limits_mm){
    const observed=[...(b.spread||[])].sort((x,y)=>x-y);
    ['点云材料短跨度','点云材料长跨度'].forEach((name,i)=>{
      const [low,high]=b.span_limits_mm[i];
      rules.interval(name,observed[i],low,high,' mm',false);
    });
  }else rules.check('最小材料跨度',b.spread?.length?Math.min(...b.spread):undefined,'>',b.min_spread_mm ?? 340*.68,' mm');
  return rules.rows;
}

// Unlike the four profiles, these counts follow the quadrilateral winding.
const guardEdges=['−Y','+X','+Y','−X'];
function guardEvidence(d){
  const {rows,check}=decisionRows();
  const blocked=[];
  const compareAxis=d.touches_border&&d.rescan&&!d.first_pose;
  if(compareAxis)check('宽轴方向变化',d.axis_change_deg,'<',d.axis_limit_deg,'°');
  d.outside_counts.forEach((n,i)=>{
    check(guardEdges[i]+' 框外延伸',n,'≤',d.outside_min-1,' 处',0);
    if(n>=d.outside_min)blocked.push(guardEdges[i]);
  });
  const parts=[];
  if(d.axis_conflict)parts.push('掩膜碰到画面边缘，首次拟合未确定位姿。复查时宽轴偏转过大，长宽方向不可靠。');
  if(blocked.length)parts.push(blocked.join('、')+' 边外仍有大段连续板面，拟合框可能切进了箱面。');
  const note='每条边检查 '+d.samples+' 个截面。框内、边线和框外 '+d.exterior_mm.join('、')+' mm 处都属于本箱掩膜，且距板面不超过 '+d.residual_mm+' mm，才计为一次延伸。任一侧达到 '+d.outside_min+' 处即拒绝。';
  return {rows,summary:parts.join(''),note,blocked};
}

// The refined edges follow the corner order, unlike the coarse 49-section scans.
const boundaryTests = {
  drop:      ['内侧落空率', '≤', 'max_drop'],
  support:   ['边缘支撑率', '≥', 'min_support'],
  occlusion: ['连续遮挡率', '≤', 'max_occlusion']
};
function boundaryRows(d,field){
  const {rows,rate,unavailable}=decisionRows();
  const [name,op,threshold]=boundaryTests[field];
  if(!Number.isFinite(d?.[threshold])||d?.edges?.length!==4){
    unavailable(name,'按批次设定');
  }else{
    d.edges.forEach((e,i)=>rate(guardEdges[i]+' '+name,e[field],op,d[threshold]*100));
  }
  return rows;
}

// Pose and reference points have separate limits. Only a competing *pair*
// of lines triggers the shift / first-exit review, never either term alone.
function referenceEvidence(d){
  if(d?.edges?.length!==4||!Number.isFinite(d.ref_min_support)||!Number.isFinite(d.ref_max_drop))return null;
  const {rows,check,rate}=decisionRows();
  const reasons=[],blocked=[];
  const support=d.edges.map(e=>e.support),drop=d.edges.map(e=>e.drop);
  const weakest=support.indexOf(Math.min(...support)),worst=drop.indexOf(Math.max(...drop));
  const overview=decisionRows();
  overview.rate('最低支撑率 · '+guardEdges[weakest],support[weakest],'≥',d.ref_min_support*100);
  overview.rate('最高落空率 · '+guardEdges[worst],drop[worst],'≤',d.ref_max_drop*100);
  let conflict=false;
  d.edges.forEach((e,i)=>{
    const name=guardEdges[i];
    const issues=[];
    if(e.support<d.ref_min_support){
      rate(name+' 支撑率',e.support,'≥',d.ref_min_support*100);
      issues.push('支撑不足');
    }
    if(e.drop>d.ref_max_drop){
      rate(name+' 落空率',e.drop,'≤',d.ref_max_drop*100);
      issues.push('落空过多');
    }
    if(e.competing){
      check(name+' 中点外移',e.shift_mm,'≤',d.competing_shift_mm,' mm');
      rate(name+' 原边证据',e.first_exit,'<',d.competing_min*100);
      issues.push('两条边线均有支撑');
      conflict=true;
    }
    if(issues.length){
      blocked.push(i);
      reasons.push(name+' 边'+issues.join('、'));
    }
  });
  const summary=reasons.length?reasons.join('，')+'。仅保留位姿，不输出 A/B。':'四边复核未通过，仅保留位姿。';
  const note=conflict?'同一边的两项同时超限才判冲突。原边证据指原边线内有材料且灰度下降至少 14 级的截面占比。':'';
  return {summary,rows,note,blocked,overview:overview.rows};
}

function depthEvidence(d){
  const {rows,rate,unavailable}=decisionRows();
  const edge=['A','+X','B','−X'][d?.max_edge_index];
  const side=edge ? edge+' 边' : '边缘';
  const fields={
    missing_fraction:'板面缺测占比',
    largest_hole_fraction:'最大连片缺测占比',
    max_edge_run_fraction:side+'最长连续缺测占比'
  };
  for(const [key,label] of Object.entries(fields)){
    const limit=d?.limits?.[key];
    if(Number.isFinite(limit))rate(label,d[key],'<',limit*100);
    else unavailable(label,'按批次设定');
  }
  const count=d?.edge_runs?.[d.max_edge_index];
  const note=Number.isInteger(count)&&d.edge_stations
    ? side+'共 '+d.edge_stations+' 个截面，最长连续缺测 '+count+' 个。' : '';
  const trigger=fields[d?.reason];
  return {rows,summary:trigger?trigger+'达到或超过上限。':'板面点云缺测过多。',note};
}

// V55 checks the longest run of low OR missing samples. Keep low-only
// measurements separate so an isolated missing depth can be distinguished.
function templateDepthEvidence(d){
  const {rows,rate}=decisionRows(),blocked=[],counts=[];
  const N=d?.samples,limit=d?.limit,combined=Array.isArray(d?.bad_run);
  const label=combined?'连续无支撑':'连续低点';
  if(!Number.isInteger(N)||N<=0||!Number.isFinite(limit)){
    return {summary:'抓取边内侧'+label+'。保留位姿，不输出参考点。',rows,blocked};
  }
  const number=n=>Number.isInteger(n)?String(n):'未记录';
  for(const [j,name] of ['A','B'].entries()){
    const low=d.low_run?.[j],run=combined?d.bad_run[j]:low;
    const sites=Number.isFinite(run)?'（'+Math.round(run*N)+' / '+N+'）':'';
    rate(name+' 边最长'+label+sites,run,'≤',limit*100);
    if(run>limit)blocked.push(j*2);
    const part=combined&&Number.isFinite(low)?'，最长连续低点 '+(100*low).toFixed(2)+'%':'';
    counts.push(name+' 边低点 '+number(d.low_counts?.[j])+' 个，缺测 '+number(d.unknown_counts?.[j])+' 个'+part);
  }
  const labels=blocked.map(j=>j===0?'A':'B').join('、');
  const summary=labels?labels+' 边内侧的'+label+'占比超过上限，仅保留位姿，不输出 A、B 参考点。':'';
  const rule=combined?'低点和缺测相邻时合并计入连续无支撑段。缺测表示该处没有有效深度。':'缺测单列，不计入连续低点。';
  const note=counts.join('。')+'。'+rule;
  return {summary,rows,blocked,note};
}

function flexSizeRows(g){
  const {rows,interval}=decisionRows();
  for(const [name,pair] of [['拟合',g.model_width_length_mm],['XYZ 复核',g.measured_width_length_mm]]){
    interval(name+'宽度',pair?.[0],323,357,' mm');
    interval(name+'长度',pair?.[1],370.5,409.5,' mm');
  }
  return rows;
}

function planeMM(value){return Number(value.toFixed(3))}

function geometryRules(a, b = {}, reg = {}) {
  if (!a?.reason) return null;
  const rules=decisionRows();
  const {rows,check,rate,interval,unavailable} = rules;
  const g = a.g || {};
  const fit = b.size_fit || g.size_fit;
  const width = fit?.observed_mm?.[0] ?? b.dims?.[0] ?? g.measured_width_length_mm?.[0];
  const length = fit?.observed_mm?.[1] ?? b.dims?.[1] ?? g.measured_width_length_mm?.[1];
  let summary, note = '';
  const minimum = values => values?.length ? Math.min(...values) : undefined;
  const failed = () => rows.filter(r => r.pass === false).map(r => r.name).join('、');
  const names = ['宽度负侧','宽度正侧','长度负侧','长度正侧'];

  switch (a.reason) {
    case 'template_cloud_insufficient':
    case 'template_registration_unstable':
    case 'template_alignment_uncertain':
    case 'template_edge_unsupported':
    case 'flex_edge_conflict':
    case 'surface_end_uncertain':
    case 'template_geometry_conflict':
      return templateFit.rejection(a,b,rules);
    case 'insufficient_plane': {
      const short = minimum(b.bbox?.slice(2));
      const round = b.rounds?.find(([, n]) => n < Math.max(60, .48 * b.sample_points));
      if (short < 42) {
        summary = '候选框太窄，无法从内部稳定采样。';
        check('外框短边', short, '≥', 42, ' px', 0);
      } else if (b.sample_points < 120) {
        summary = '候选区域内的有效三维采样点不足。';
        check('有效采样总数', b.sample_points, '≥', 120, ' 个', 0);
        note = Number.isFinite(b.edge_sample_count)?
          '内部和边缘的有效采样点合计须达到 120 个。':'只统计掩膜内部按步长采到的有效点。';
      } else if (b.hypotheses === 0) {
        summary = '抽取的三点组合都无法确定稳定的平面。';
        check('有效平面假设', b.hypotheses, '≥', 1, ' 组', 0);
        note = (Number.isFinite(b.hypothesis_count)?'共尝试 '+b.hypothesis_count+' 组。':'')+
          '三点过于接近或近乎共线的组合会被剔除。';
      } else if (round) {
        const [distance, count] = round;
        summary = '能落在同一平面附近的采样点太少，无法确认箱面。';
        check('距平面 ≤ ' + planeMM(distance) + ' mm 的点', count, '≥',
              Math.max(60, Math.ceil(.48 * b.sample_points)), ' 个', 0);
        note = '共采样 ' + b.sample_points + ' 个有效点。每轮修正至少需要 60 个内点，且占有效采样总数的 48% 以上。';
      } else if (Number.isFinite(b.plane_material_count)&&b.plane_material_count<120) {
        summary = '平面已拟合，靠近该平面的实测点不足，无法确定板面轮廓。';
        check('近板面有效点', b.plane_material_count, '≥', 120, ' 个', 0);
      } else if (b.projection_invalid_count > 0) {
        summary = '部分轮廓点无法投到相机前方的板面，不能从轮廓计算三维矩形。';
        check('无效投影点', b.projection_invalid_count, '≤', 0, ' 个', 0);
        note = (b.projection_count ? '共检查 ' + b.projection_count + ' 个轮廓点。' : '') +
          '每个点的三维坐标都要有效，且深度 Z 必须大于 0。';
      } else if (Number.isFinite(b.initial_short_mm) && b.initial_short_mm < 40) {
        summary = '将轮廓投到三维平面后，初始矩形太窄，无法稳定确定箱面。';
        check('初始矩形短边', b.initial_short_mm, '≥', 40, ' mm');
      } else if (b.normal) {
        summary = '已拟合平面，但未能从外轮廓恢复初始矩形。';
        unavailable('轮廓点数', '≥ 4 个');
        unavailable('投影深度', '全部有限且 > 0');
        unavailable('矩形短边', '≥ 40 mm');
        note = '本帧没有记录这三项的实测值，无法确定是哪一项触发。';
      } else if (b.rounds?.length && Number.isFinite(b.sample_points)) {
        summary = '靠近平面的点过于集中，无法稳定确定板面方向。';
        unavailable('第二主方向方差', '> 1 mm²');
        note = '精修点数达到要求，但空间分布检查没有通过，历史记录未保存方差值。';
      } else {
        summary = '箱面拟合失败，当前记录不足以还原具体子条件。';
        unavailable('有效采样总数', '≥ 120 个');
      }
      break;
    }
    case 'mask_size_or_truncation':
      if(b.template_fit)return templateFit.rejection(a,b,rules);
      seedChecks(b,rules);
      summary = failed() ? failed() + '不在初筛范围内，无法据此确定完整箱面。' : '初始尺寸或材料跨度未通过检查。';
      note = b.span_limits_mm?'先核对外轮廓及近板面点的两个实测跨度。轮廓可能包含突出结构，只有实测材料符合单箱范围才继续检查。':'按 340 × 390 mm 板面初筛。最小材料跨度取两个方向中较短的实测范围，尺寸异常也可能与遮挡有关。';
      break;
    case 'unreliable_plane':
      check('平面噪声', b.noise, '≤', 4, ' mm', 3);
      check('正视程度', b.facing, '≥', .48, '', 3);
      summary = b.noise > 4 ? '点云偏离平面的波动过大，箱面方向不稳定。' : '相机斜看箱面的角度太大，边界定位不可靠。';
      note = '正视程度越接近 1，表示越接近正对箱面。';
      break;
    case 'insufficient_four_edges': {
      check('四边联合评分', b.joint_score, '≥', 1.05, '', 3);
      const weak = [];
      (b.scan || []).forEach((edge, i) => {
        if (!edge.support?.length) return;
        const total = edge.support.length;
        const n = edge.support.filter(Boolean).length;
        // np.array_split puts longer slices first (10/10/10/10/9 for 49 samples).
        const good = edge.sectors?.filter((count, j) =>
          count > .25 * (Math.floor(total / 5) + Number(j < total % 5))).length;
        const needed = Math.ceil(.35 * total);
        if (n >= needed && good >= 3) return;
        weak.push(names[i]);
        check(names[i] + '有效截面', n, '≥', needed, ' 个', 0);
        check(names[i] + '达标分段', good, '≥', 3, ' 段', 0);
      });
      summary = weak.length ? weak.join('、') + '缺少连续的边界证据，四条边无法一起确定。'
                            : '四边组合的总评分偏低，无法稳定确定四个角点。';
      note = '每侧 49 个截面至少 18 个有效（≥ 35%），且 5 段中至少 3 段的有效比例 > 25%。评分还考虑尺寸和中心偏移，负值表示组合受罚。';
      break;
    }
    case 'clipped': {
      const [h,w] = reg.working_shape || [];
      for (const [i, p] of (b.quad || []).entries()) {
        for (const [j, end] of [w-2, h-2].entries()) {
          if (p[j] < 1 || p[j] > end) {
            interval('角点 ' + (i + 1) + ' · ' + 'XY'[j], p[j], 1, end, ' px');
          }
        }
      }
      if (!rows.length) unavailable('角点位置', '距四周至少 1 px');
      summary = '拟合角点落在可用画面之外，无法确认完整的箱面轮廓。';
      note = '按工作图像的像素坐标检查，左上角为原点，四周各留出 1 像素。';
      break;
    }
    case 'incomplete_depth_coverage':
      return depthEvidence(b.depth_check||g.depth_check);
    case 'incomplete_face_coverage': {
      const weakest = minimum(b.sections);
      rate('掩膜归属', b.owned, '≥', 84);
      rate('平面内点', b.on, '≥', 43);
      rate('材料覆盖', b.material, '≥', 67);
      rate(weakest == null ? '最弱分段' : '第 ' + (b.sections.indexOf(weakest)+1) + ' 段材料覆盖', weakest, '≥', 36);
      summary = failed() ? failed() + '不足，实测数据无法支撑整个拟合框。' : '板面覆盖检查未通过。';
      note = '在 39 × 49 个采样位置检查。平面内点距箱面 < 10 mm，材料点允许 −12 至 +38 mm 起伏，两者都须在本箱掩膜内。';
      break;
    }
    case 'mixed_depth':
      rate('异常深度占比', b.mixed, '≤', 9);
      summary = '框内有太多点明显高于或低于板面，可能混入其他物体。';
      note = '仅将高于板面 42 mm 或低于板面 35 mm 的有效点计作异常，分母是全部采样位置。';
      break;
    case 'template_reference_drop':
      return templateDepthEvidence(g.reference_depth||b.reference_depth);
    case 'rim_reference_unconfirmed': {
      const evidence=referenceEvidence(b.boundary||g.boundary);
      if(evidence&&evidence.rows.length)return evidence;
      summary='四边复核未通过，仅保留位姿。';
      unavailable('参考点边缘复核','按批次设定');
      break;
    }
    case 'rim_depth_mismatch':
    case 'boundary_unconfirmed':
    case 'rim_occlusion': {
      const field={rim_depth_mismatch:'drop',boundary_unconfirmed:'support',rim_occlusion:'occlusion'}[a.reason];
      const rim=b.boundary||g.boundary;
      const checks=boundaryRows(rim,field);
      const sides=guardEdges.filter((_,i)=>checks[i]?.pass===false);
      const which=sides.length?sides.join('、')+' 边':'边缘';
      const message={
        drop:which+'内侧的实测点明显低于箱面，边线可能越过板面。',
        support:which+'缺少连续的边界证据，无法确认箱面。',
        occlusion:which+'局部遮挡超限，仅保留位姿，不输出 A/B。'
      };
      let note='';
      if(field==='support'){
        const unknown=checks.flatMap((row,i)=>{
          const missing=rim?.edges?.[i]?.unknown;
          return row.pass===false&&missing>0 ? [guardEdges[i]+' 边有 '+Number((missing*100).toFixed(2))+'% 的截面深度不足'] : [];
        });
        if(unknown.length)note=unknown.join('，')+'。缺测不计作落空。';
      }else if(field==='occlusion'){
        note='每条边单独计算，取连续被挡截面数的最大值除以 65。';
      }else note='向内 6、10、14 mm 处至少两点的相对高度 < −12 mm，计为一次落空。';
      return {summary:message[field],rows:checks,note};
    }
    case 'truncated_axis_conflict':
    case 'board_continues_outside': {
      const guard=b.board_guard||g.board_guard;
      if(guard)return guardEvidence(guard);
      summary='框外延伸或方向复核未通过，此次记录缺少详细测量值。';
      unavailable('板面边界复核','按批次设定');
      break;
    }
    case 'inconsistent_board_fits': {
      const diff=b.fit_disagreement||g.fit_disagreement;
      check('宽边夹角', diff?.axis_deg, '<', 8, '°');
      check('中心距离', diff?.center_mm, '≤', 20, ' mm');
      summary='同一箱面的两次拟合对宽边方向或中心位置判断不一致，暂不输出位姿。';
      note='对照初始掩膜与板面材料两种起点。比较宽边方向时已消除 180° 对称的影响。';
      break;
    }
    case 'width_or_orientation_uncertain':
      interval(fit?'观测宽度':'拟合宽度', width, 317.9, 362.1, ' mm');
      check('长宽比', length / width, '≥', 1.06, '', 3);
      summary = failed() ? failed() + '不符合要求，不能可靠判断哪两条边是宽边。' : '宽边方向未通过几何检查。';
      note = fit?'观测宽度相对 340 mm 的允许偏差为 ±6.5%。长宽比用实测边间距计算。':'位姿检查允许宽度相对 340 mm 偏差 ±6.5%。长宽比用拟合长度除以宽度。';
      break;
    case 'overlapping_faces':
      rate('重叠面积占比', b.overlap?.[0], '≤', 2.5);
      summary = '与已保留的' + (b.overlap?.[1] ? ' #' + b.overlap[1].slice(4) : '相邻箱面') + ' 重叠过多，保留评分更高的箱面。';
      note = '重叠率等于投影四边形的相交面积除以较小箱面的面积。';
      break;
    case 'foreground_occlusion': {
      const review=b.occlusion_review||g.occlusion_review;
      rate(review?'复核后最大连续遮挡':'最大连续遮挡占比',review?.remaining_ratio??b.occlusion, '≤', (review?.limit??.012)*100);
      const part=review?.regions.find(r=>r.reason!=='neighbor_step');
      summary=occlusionExplanation(part);
      if(part?.reason==='neighbor_projection'&&part.outside_ratio!=null){
        rate('外扩双框外的点',part.outside_ratio,'≥',95);
        rate('框内连续前景',part.core_ratio,'≤',1.2);
        rate('被挡边材料支撑',part.board_support,'≥',72);
        if(review.peer_projection_overlap!=null)rate('其他箱面重叠',b.overlap?.[0],'≤',2.5);
        const issues=[];
        if(part.outside_ratio<.95)issues.push('框外点比例不足');
        if(part.core_ratio>.012)issues.push('框内仍有连续前景');
        if(part.board_support<.72)issues.push('被挡边的材料支撑不足');
        if(review.peer_projection_overlap!=null&&b.overlap?.[0]>.025)issues.push('仍与其他箱面冲突');
        if(issues.length)summary='邻箱和本箱在三维中分开，但'+issues.join('、')+'，不输出位姿。';
      }
      note=review?'最大保留区域仍超过上限。点云能显示遮挡，无法确认真实受力。':'先找高出板面 45 mm 以上的点，再用最大连续区域面积除以内缩后的箱面面积。';
      break;
    }
    case 'projection_reference_withheld': {
      const review=b.occlusion_review||g.occlusion_review;
      rate('保留的连续遮挡',review?.remaining_ratio??b.occlusion,'≤',(review?.limit??.012)*100);
      summary='两块箱面在三维中分开，视角遮挡仍超过参考点上限。只保留位姿，不输出 A/B。';
      note='第 9 步列出实际前景点与邻箱顶面、两块箱面边界的关系。';
      break;
    }
    case 'flex_size_unconfirmed':
    case 'width_unconfirmed':
    case 'length_unconfirmed':
    case 'edge_backing_unconfirmed': {
      if (a.reason !== 'edge_backing_unconfirmed') {
        if(a.reason==='flex_size_unconfirmed'||g.fitted_end_probes||['direct_rim','section_rim','flex_rim'].includes(g.geometry_source)){
          const result=flexSizeRows(g);
          const failures=result.filter(r=>r.pass===false).map(r=>r.name);
          return {summary:(failures.join('、')||'板面尺寸')+'超出标称尺寸的 ±5%，仅保留位姿。',rows:result,
            note:'拟合框尺寸和独立点云复核尺寸都须达标，才能输出 A、B 参考点。'};
        }
        interval(fit?'观测宽度':'板面宽度', width, 323, 357, ' mm');
        interval(fit?'观测长度':'板面长度', length, 370.5, 409.5, ' mm');
        summary = '已算出位姿，但'+(fit?'实测边间距':'板面尺寸')+'偏离标称值超过 5%，暂不发布抓取参考点。';
        note = '参考点复核要求宽度和长度分别在 340 mm、390 mm 的 ±5% 范围内。';
      } else {
        for (const [i, side] of ['A','B'].entries()) {
          rate(side + (g.fitted_end_probes?' 侧拟合端部':' 侧标称端部'), (g.fitted_end_probes??g.nominal_end_probes)?.[i]?.backing, '≥', 55);
          rate(side + ' 侧中点内侧', g.observed_width_edge_centers?.[i]?.backing, '≥', 60);
          rate(side + ' 侧宽边截面', g.edge_support?.[i*2], '≥', 50);
        }
        summary = '已算出位姿，但' + (failed() || '边缘') + '支撑不足，暂不发布抓取参考点。';
        note = 'A、B 两侧都要通过。端部按'+(g.fitted_end_probes?'拟合宽度和长度':'标称长度')+'取样，中点按拟合宽边向内 4 至 20 mm 取样，宽边截面统计整条边的有效支撑。';
      }
      break;
    }
    default:
      return null;
  }
  return {summary, rows, note};
}

