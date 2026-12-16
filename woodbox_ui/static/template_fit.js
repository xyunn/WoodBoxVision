'use strict';

// Draw only the stages recorded for this candidate.
const templateFit = (() => {
  const quad = q => Array.isArray(q)&&q.length===4&&q.every(
    p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)) ? q : null;
  const sideName=i=>['A 边（−Y）','+X 侧边','B 边（+Y）','−X 侧边'][i];
  const sources={depth_step:'深度转折',depth_scan:'深度扫描',surface_end:'材料端点'};
  function frames(k,b){
    const fit=b.template_fit||{};
    if(fit.method==='section_rim')return [null,k===5?null:quad(b.quad)||quad(fit.fitted_quad)];
    return k===5 ? [quad(fit.seed_quad),quad(fit.cloud_quad)] :
      [quad(fit.cloud_quad),quad(b.quad)||quad(fit.fitted_quad)];
  }
  const failedFit=(k,b)=>k===6&&['mask_size_or_truncation','flex_edge_conflict','template_geometry_conflict'].includes(b.template_fit?.reason);
  // Recorded segment endpoints are in working RGB coordinates. In the
  // oblique view lift both endpoints onto the measured plane first.
  function sections(b,project){
    const lines=b.section_lines;
    if(!Array.isArray(lines)||!lines.length)return '';
    const stride=Math.ceil(lines.length/48);
    let marks='';
    for(let i=0;i<lines.length;i+=stride){
      const s=lines[i];
      if(!Array.isArray(s)||s.length!==4||!s.every(Number.isFinite))continue;
      const a=project(s.slice(0,2)),z=project(s.slice(2));
      if(a?.every(Number.isFinite)&&z?.every(Number.isFinite))marks+=seg(a,z,'#ffcc52',1);
    }
    return '<g class="contourSamples sectionLines" opacity=".9" pointer-events="none">'+marks+'</g>';
  }
  function draw(k,b,project=p=>p){
    if(k===5&&b.template_fit?.method==='section_rim')
      return sections(b,project)+contourFit.samples(b,project);
    const [base,result]=frames(k,b);
    function outline(q,dashed){
      if(!q)return '';
      const points=quad(q.map(p=>project(p)));
      return points?shape([points],dashed?'#ffbb39':failedFit(k,b)?'#ff5147':'#36edb2',0,
        dashed?'stroke-dasharray="6 4"':'',dashed?1.4:1.1):'';
    }
    const lowSupport=k===6&&b.template_fit?.reason==='template_edge_unsupported'&&result;
    const rejected=lowSupport?boundaryMarks(b.boundary,result.map(p=>project(p)),['support']):
      k===6&&result&&b.template_fit?.ambiguous_surface_edges?
        markBlockedSides(result.map(p=>project(p)),b.template_fit.ambiguous_surface_edges,'#ff5147'):'';
    let samples=contourFit.samples(b,project);
    if(k===6&&b.template_fit?.method==='section_rim'){
      const points=(list,col,r)=>(list||[]).map(pt=>{
        const q=project(pt);
        return q?.every(Number.isFinite)?dot(q,r,col,'#1b1c1d88'):'';
      }).join('');
      samples='<g class="contourSamples sectionPicks" pointer-events="none">'+
        points(b.section_depth_uv,'#6ce4ff',2.45)+points(b.section_rgb_uv,'#ffcc52',1.95)+
        points(b.contour_holdout,'#ee9eff',2.4)+'</g>';
    }
    return outline(result,false)+outline(base,true)+samples+rejected;
  }
  function stage(k,b,fit,version){
    const d=b.template_fit||{},cloud=k===5,hybrid=d.method==='xyz_rigid_weak_rgb';
    const section=version>=56||d.method==='section_rim';
    const direct=section||version===55||d.method==='direct_rim';
    const flex=direct||version===54||d.method==='flex_rim';
    const [base,result]=frames(k,b);
    const legend=[];
    const initial=direct?'点云初拟合框':'点云配准框';
    if(cloud&&section&&b.section_lines?.length)legend.push('黄线为采样截面');
    if(base)legend.push(cloud?(direct?'橙色虚线为轮廓范围':'橙色虚线为初始模板'):'橙色虚线为'+initial);
    if(result)legend.push(failedFit(k,b)?'红色为未通过的拟合框':'绿色为'+(cloud?initial:'最终拟合框'));
    if(!cloud&&result&&d.reason==='template_edge_unsupported')legend.push('红线为支撑不足的边');
    if(!cloud&&result&&d.ambiguous_surface_edges?.length)legend.push('红线为端点分布不稳定的边');
    if(section&&!cloud){
      if(b.section_depth_uv?.length)legend.push('蓝点为深度交点');
      if(b.section_rgb_uv?.length)legend.push('黄点为 RGB 交点');
    }else if(b.contour_points?.length)legend.push(section?'白点用于拟合':direct?'白点为板面轮廓点':'白点参与配准');
    if(b.contour_holdout?.length)legend.push('紫点用于复核');
    const note=legend.length?legend.join('，')+'。':'本步没有可显示的四边或轮廓点。';
    const metrics=direct?[]:[[flex?'模板初值 · 宽 × 长':'固定模板宽 × 长',flex&&d.initial_mm?contourFit.dimensions(d.initial_mm):'340 × 390 mm']];
    if(direct&&!section&&d.initial_mm)metrics.push(['板面轮廓初拟合 · 宽 × 长',contourFit.dimensions(d.initial_mm)]);
    const add=(label,x,unit=' mm',digits=2)=>{
      if(Number.isFinite(x))metrics.push([label,x.toFixed(digits)+unit]);
    };
    if(!cloud&&!flex&&d.xyz_span_mm)metrics.push(['配准点云跨度 · 宽 × 长',contourFit.dimensions(d.xyz_span_mm)]);
    if(cloud){
      add('近板面有效点',d.material_points,'',0);
      if(section)add('有效截面数',b.section_lines?.length,' / 260',0);
      add(direct?'拟合轮廓点数':'配准点数',d.fit_count,'',0);
      add('留出点数',d.holdout_count,'',0);
      add('迭代次数',d.iterations,'',0);
      add('中心平移',d.shift_mm);
      add('平面内转角',d.angle_deg,'°');
      add('多初值最大角点差',d.jitter_mm);
      add('初始框 · 留出点中位距离',d.seed_error_mm);
      add(initial+' · 留出点中位距离',d.cloud_error_mm);
      add(initial+' · 留出点 P90',d.cloud_p90_mm);
    }else{
      const measured=d.observed_mm||fit?.observed_mm||b.dims;
      if(flex){
        const model=d.fitted_mm||fit?.model_mm;
        if(section){
          add('存在多个深度交点的截面',d.multi_xyz,'',0);
          add('存在多个 RGB 交点的截面',d.multi_rgb,'',0);
          add('选用的深度交点',b.section_depth_uv?.length,'',0);
          add('选用的 RGB 交点',b.section_rgb_uv?.length,'',0);
          add('灰度差下限',d.rgb_min,' 级',0);
          if(d.edge_policy==='rgb_first'){
            if(Array.isArray(d.rgb_share)&&Array.isArray(d.native_rgb_share)){
              for (const i of [0,2,1,3]) {
                const share=[d.rgb_share[i],d.native_rgb_share[i]].map(v=>pct(v)).join(' / ');
                metrics.push([sideName(i)+' RGB 权重 · 初拟 / 精修',share]);
                metrics.push([sideName(i)+' RGB 截面 · 候选 / 采用 / 精修',
                  [d.rgb_candidates[i],d.rgb_fit_stations[i],d.native_rgb_stations[i]].join(' / ')]);
              }
            }
            if(d.rgb_window_mm)metrics.push(['交点允许偏差 · 初拟 / 精修','±'+d.rgb_window_mm[0]+' / ±'+d.native_rgb_window_mm+' mm']);
          }else if(d.rgb_window_mm)metrics.push(['RGB 搜索范围（有 / 无深度转折）',d.rgb_window_mm.map(x=>'±'+x+' mm').join(' / ')]);
        }
        if(direct&&d.joint_mm)metrics.push(['联合拟合 · 宽 × 长',contourFit.dimensions(d.joint_mm)]);
        if(model)metrics.push([direct?'最终拟合 · 宽 × 长':'联合拟合 · 宽 × 长',contourFit.dimensions(model)]);
        if(measured)metrics.push(['XYZ 复核 · 宽 × 长',contourFit.dimensions(measured)]);
        add('RGB 引起的中心移动',d.rgb_correction_mm);
        add('RGB 引起的转角变化',d.rgb_correction_deg,'°');
        d.rgb_edge_delta_mm?.forEach((value,i)=>{
          if(!Number.isFinite(value))return;
          const n=d.rgb_fit_stations?.[i];
          const count=Number.isInteger(n)?' · '+n+'/65 个截面':'';
          metrics.push([sideName(i)+' RGB 位移',(value>0?'+':'')+value.toFixed(2)+' mm'+count]);
        });
        if(direct)add('原始分辨率修正转角',d.native_angle_deg,'°');
        if(direct)d.native_stations?.forEach((n,i)=>{
          if(!Number.isInteger(n))return;
          const shift=d.native_shift_mm?.[i];
          const value=Number.isFinite(shift)?(shift>0?'+':'')+shift.toFixed(2)+' mm · ':'';
          metrics.push([sideName(i)+' 边线微调',value+n+'/83 个截面']);
        });
      }else if(measured)metrics.push(['独立边缘观测 · 宽 × 长',contourFit.dimensions(measured)]);
      add('边缘优化平移',d.edge_shift_mm);
      add('边缘优化转角',d.edge_angle_deg,'°');
      add(initial+' · 留出点中位距离',d.cloud_error_mm);
      add('优化框 · 留出点中位距离',d.edge_error_mm);
      add('优化框 · 留出点 P90',d.edge_p90_mm);
      if(Array.isArray(b.boundary?.edges))b.boundary.edges.forEach((edge,i)=>{
        if(!Number.isFinite(edge.support))return;
        if(!hybrid&&!flex){
          metrics.push([guardEdges[i]+' 边支撑率',pct(edge.support)]);
          return;
        }
        const source=sources[d.span_source?.[i]]||'点云';
        const value=edge.rgb_added>0 ? '点云 '+pct(edge.xyz_support)+' → RGB 辅助后 '+pct(edge.support) : '点云 '+pct(edge.support);
        metrics.push([sideName(i)+(flex?' 支撑率 · ':' · ')+source,value,edge.support>=b.boundary.min_support]);
        if(Number.isFinite(edge.verification_offset_mm))add(sideName(i)+' 复核位置偏移',edge.verification_offset_mm,' mm',0);
      });
    }
    if(cloud&&Array.isArray(b.spread))metrics.push(['近板面材料跨度',contourFit.dimensions(b.spread)]);
    const rules=conditions(d,k+1,decisionRows());
    const checks=rules.map(r=>[esc(r.name),esc(r.value+' · '+r.limit),r.pass]);
    const method=section?(cloud?
      '沿候选轮廓取横截面，从箱面内部向外检查点云，记录连续板面结束的位置。':
      '沿截面寻找明暗分界，用点云复核。图像证据不足的边由几何定位。'):
      cloud&&direct?
      '将板面实测点投影到局部平面，去除两端离群点后估计方向。沿四侧寻找连续板面的终点，用这些点初步拟合四条边。':
      direct?'沿点云高度转折和板面端点寻找 RGB 边缘，四条边共用一个转角。再用原始分辨率的点云和颜色微调边线，沿最终四边重新测量宽长。':
      cloud?(flex?'将 340 × 390 mm 模板与板面点云对齐，估计初始中心和朝向。下一步再根据四边实测位置确定宽度和长度。':
      '从箱面附近的实测点估计模板中心和方向。沿四边提取轮廓点，与定尺矩形做刚性配准。'):
      flex?'结合点云转折、材料端点和 RGB 边缘拟合四条边。四条边共用一个转角，宽度和长度可变。沿拟合框重新读取 XYZ，独立复核边间距。':
      hybrid?'点云确定模板中心和转角。仅当某边的点云支撑率低于 '+pct(b.boundary.ref_min_support)+' 时，才用 RGB 辅助确认边界，矩形位置保持不变。':
      '结合 RGB 边缘和深度变化优化四条边。保持模板尺寸，优先选择内侧材料连续的矩形。';
    const more=section?(cloud?
      '<p>每侧取 65 个截面，每三个留出一个用于复核。截面沿各自的板面终点向内外各延伸 35 mm。图中只画部分截面。</p>':
      '<p>每条边先取 65 个截面，原始分辨率精修另取 83 个。RGB 权重最高 70%，为零表示该阶段只用了几何证据。</p>'):
      cloud&&direct?
      '<p>每个方向去掉投影两端各 0.6% 的点，选取面积最小的朝向。沿每条边每隔 8 mm 取一个截面，每三个截面留出一个复核。</p>'+
      '<p>四条边共用一个转角，每条边单独估计位置。偏离边线较远的点权重较低。P90 表示九成复核点到对应边线的距离不超过该值。</p>':
      cloud?
      '<p>将实测点投到箱面，取第 0.6 至 99.4 百分位之间的距离估算宽长跨度。沿四边每隔 8 mm 取一个截面，每三个截面留出一个用于复核。</p>'+
      '<p>从三组初始位置和角度出发，把轮廓点匹配到最近的矩形边，反复更新平移和旋转。留出点的距离按最近框边计算，P90 表示九成留出点的距离不超过该值。</p>':
      flex?
      '<p>每边取 65 个截面。边内须有实测材料，灰度响应至少 14 级，且沿边至少有两个相邻截面佐证。深度转折可靠时，在其附近 6 mm 内寻找 RGB 边缘，其他截面在点云估计位置附近 10 mm 内搜索。</p>'+
      '<p>拟合时迭代六轮，每条边的 RGB 权重不超过点云证据权重。去掉 RGB 权重再拟合一次，两次结果的边线位置差即 RGB 位移，正值向外，负值向内。截面数表示参与 RGB 拟合的位置数。</p>'+
      (direct&&d.native_stations?'<p>微调时每边检查 83 个原始点云截面。至少 14 个截面有一致的高度转折，且沿边五段中至少三段各有两个有效截面，转折偏移中位数在 ±8 mm 内，才采纳该边的原始深度。原图灰度边缘只在已确认深度转折的边上辅助微调，搜索范围为 ±6 mm。位移正值向外，负值向内。</p>':'')+
      (b.boundary?'<p>拟合后再检查支撑率。定位要求每边至少 '+pct(b.boundary.min_support)+'，输出参考点要求每边至少 '+pct(b.boundary.ref_min_support)+'。</p>' : ''):
      hybrid?
      '<p>每条边取 65 个截面，寻找深度突变或连续下降。用相对两边的实测位置确定中心，四条边共用一个转角。转折不足时，用深度扫描或板面材料端点测量边间距。</p>'+
      '<p>定位要求每边支撑率至少 '+pct(b.boundary.min_support)+'，参考点复核要求至少 '+pct(b.boundary.ref_min_support)+'。弱边可在距模板边不超过 8 mm 的实测位置复核，正值向外，负值向内。复核不移动模板。</p>':
      '<p>沿每条边取 65 个截面，比较保持原位、半量调整、完整调整和四边联合优化。联合优化分别调整宽、长两个方向的平移量，四条边共用一个转角。</p>'+
      '<p>点云跨度按优化后两组相对边的轮廓点中位位置计算。另用图像与深度截面独立测量边间距，复核尺寸。模板固定为 340 × 390 mm。</p>';
    return {note,method,metrics,checks,more,overlay:draw(k,b),result};
  }
  function conditions(d,step,rules){
    for(const row of d.checks||[]){
      if(!Number.isFinite(row.threshold)||row.stage!==step)continue;
      const unit=row.unit||'';
      rules.check(row.name,row.value,row.op,row.threshold,unit==='%'||unit==='°'?unit:unit?' '+unit:'');
    }
    if(step===7&&['xyz_rigid_weak_rgb','flex_rim','direct_rim','section_rim'].includes(d.method)&&(!d.reason||d.reason==='surface_end_uncertain')){
      d.span_source?.forEach((source,i)=>{
        if(source==='surface_end')rules.check(sideName(i)+' 端点离散度',d.rim_mad_mm?.[i],'≤',6,' mm');
      });
    }
    return rules.rows;
  }
  function rejection(a,b,rules){
    const d=b.template_fit||{};
    conditions(d,failedStep(a)+1,rules);
    if(a.reason==='surface_end_uncertain'){
      return {summary:'深度转折不足，沿边测得的材料端点位置分散，无法确认边线。',rows:rules.rows.filter(r=>r.pass===false),
        note:'端点离散度取各截面端点到其中位位置的绝对距离中位数。'};
    }
    if(a.reason==='flex_edge_conflict'){
      const failed=rules.rows.filter(r=>r.pass===false);
      const label=failed.map(r=>r.name).join('、');
      return {summary:label?label+'未通过，无法确认四边拟合结果。':'四边拟合结果未通过复核。',rows:failed,
        note:'RGB 位移取同一批输入分别启用、关闭 RGB 边缘后，两次拟合的边线位置差。'};
    }
    if(a.reason==='template_edge_unsupported'&&['flex_rim','direct_rim','section_rim'].includes(d.method)&&!b.boundary){
      return {summary:'至少一条边没有足够的有效观测，未能完成四边拟合。',rows:[],note:'尚未得到拟合框，未执行边缘支撑率复核。'};
    }
    if(a.reason==='template_edge_unsupported'&&['xyz_rigid_weak_rgb','flex_rim','direct_rim','section_rim'].includes(d.method)&&b.boundary?.edges){
      const failed=boundaryRows(b.boundary,'support').filter(r=>r.pass===false);
      if(failed.length)return {summary:'这些边的有效截面比例未达到定位要求。',rows:failed,
        note:'每条边取 65 个截面，只有内侧存在实测材料时，RGB 边缘才可补充点云证据。'};
    }
    if(a.reason==='mask_size_or_truncation'&&['direct_rim','section_rim'].includes(d.method)){
      const failed=rules.rows.filter(r=>r.pass===false);
      const issues=failed.map(r=>r.name.replace(/下限$/,'偏小').replace(/上限$/,'偏大'));
      const summary=(issues.join('，')||'拟合尺寸超出单箱范围')+'，无法确认完整箱面。';
      return {summary,rows:failed,note:'四边拟合完成后，宽度和长度分别按标称尺寸的 80% 至 115% 检查，均含端点。'};
    }
    const summary=a.reason==='mask_size_or_truncation'?'板面点云的实测范围不符合单箱要求。':reasons[a.reason][1];
    const failed=rules.rows.filter(r=>r.pass===false);
    if(a.reason==='template_cloud_insufficient'&&d.method==='section_rim'){
      return {summary:'有效截面不足，无法确定完整箱面。',rows:failed,
        note:'每侧分别检查拟合点数和复核点数。'};
    }
    if(a.reason==='template_cloud_insufficient'&&d.method==='direct_rim'){
      const sparse=failed.some(r=>/点/.test(r.name));
      return {summary:sparse?'至少一条边的轮廓点数量不足，无法确认四边。':failed.length?'板面跨度不足或异常，无法继续拟合四边。':summary,
        rows:failed,note:sparse?'四条边分别检查拟合点数和复核点数。表中列出各项的最小值。':''};
    }
    const note=a.reason==='template_registration_unstable'&&!['direct_rim','section_rim'].includes(d.method)&&!failed.length&&!d.cloud_quad?
      '多组初始位置未能全部求得稳定解。':'';
    return {summary,rows:failed,note};
  }
  return {draw,stage,rejection};
})();
