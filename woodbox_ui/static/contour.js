'use strict';

// The decision and observed dimensions come from the selected reconstruction.
// Candidate metrics remain diagnostic when the registered template is not used.
const contourFit = (() => {
  const reasons = {
    insufficient_contour:'可用的板面轮廓不足',
    ambiguous_fit:'轮廓距离或边线归属未通过',
    unstable_fit:'配准未稳定或位姿改动过大',
    edge_conflict:'试算框与边缘证据冲突',
    optical_conflict:'抓取边的原图边缘或内侧材料复核未通过',
    side_conflict:'侧边额外偏移或内侧材料缺失增加',
    no_gain:'轮廓贴合改善不足',
    depth_guard:'新框点云完整性未通过',
    board_guard:'新框未通过板面检查',
    occlusion:'新框存在遮挡风险',
    neighbor_conflict:'新框与相邻木箱冲突',
    reference_guard:'新框未通过参考点复核'
  };
  const short = d => d.decision==='applied'?'采用配准框':'沿用原拟合';
  function why(d){
    if(!Number.isInteger(d.fit_count)){
      if(d.reason==='occlusion')return '涉及遮挡判定，跳过配准';
      if(d.reason==='reference_guard')return '原框参考边未确认，跳过配准';
    }
    return reasons[d.reason]||'新框未获充分支持';
  }
  const label = d => short(d)+(d.decision==='applied'?'':' · '+why(d));
  const number = n => Number.isFinite(n)?n.toFixed(2):'—';
  const dimensions = v => v?.length===2&&v.every(Number.isFinite)
    ?v.map(n=>String(Number(n.toFixed(2)))).join(' × ')+' mm':'—';
  function metrics(d,g){
    const rows=[['输出选择',short(d)]];
    if(d.decision!=='applied')rows.push(['保留原因',why(d)]);
    const pair=(name,x,y,unit,places=2,scale=1)=>{
      if([x,y].every(Number.isFinite))rows.push([name,(x*scale).toFixed(places)+' → '+(y*scale).toFixed(places)+unit]);
    };
    rows.push(['原拟合宽 × 长',dimensions(d.before_wh_mm)]);
    if(d.contour_wh_mm)rows.push(['点云轮廓跨度',dimensions(d.contour_wh_mm)]);
    rows.push(['输出宽 × 长',dimensions(g.model_width_length_mm)]);
    if(Number.isInteger(d.fit_count)&&Number.isInteger(d.holdout_count))
      rows.push(['拟合点 / 留出点',d.fit_count+' / '+d.holdout_count]);
    if(Number.isInteger(d.rgb_agree_count))rows.push(['RGB 与点云一致',d.rgb_agree_count+' 个拟合点']);
    pair('留出点中位距离',d.before_median_mm,d.after_median_mm,' mm');
    pair('留出点 P90 距离',d.before_p90_mm,d.after_p90_mm,' mm');
    pair('RGB 边缘支持率',d.rgb_before,d.rgb_after,'%',1,100);
    const ab=d.native_ab_after_px||d.native_ab_proposed_px;
    if(d.native_ab_before_px && ab){
      for(const [i,name] of ['A','B'].entries())
        pair('原图 '+name+' 边平均距离'+(d.decision==='applied'?'':' · 试算'),d.native_ab_before_px[i],ab[i],' px');
      rows.push(['允许增加','每边 ≤ 1.5 px，平均 ≤ 1 px']);
    }
    if(d.side_mean_px?.length===3){
      rows.push(['侧边平均距离 · 原框 / 仅定尺 / 配准',d.side_mean_px.map(number).join(' / ')+' px']);
      rows.push(['侧边上限',number(Math.max(...d.side_mean_px.slice(0,2))+1)+' px']);
      rows.push(['侧边低点',d.side_far_counts.join(' → ')]);
      rows.push(['侧边缺测',d.side_unknown_counts.join(' → ')]);
    }
    if(d.alignment_source){
      const source={rgb_a:'A 边约束',rgb_b:'B 边约束',icp_1:'点云与图像联合配准','icp_0.5':'保留部分原始方向约束',icp_0:'保留原方向与纵向位置'};
      rows.push(['配准方式',source[d.alignment_source]||'刚性配准']);
    }
    if(Number.isFinite(d.shift_mm))rows.push(['试算中心位移',number(d.shift_mm)+' mm']);
    if(Number.isFinite(d.angle_deg))rows.push(['试算转角',number(d.angle_deg)+'°']);
    if(Number.isFinite(d.jitter_mm))rows.push(['多初值最大角点差',number(d.jitter_mm)+' mm']);
    return rows;
  }
  function samples(b,project=p=>p){
    if(!b.contour_points?.length&&!b.contour_holdout?.length)return '';
    const group=(list,color,r)=>(list||[]).map(pt=>{
      const p=project(pt);
      return p&&p.every(Number.isFinite)?dot(p,r,color,'#24272a99'):'';
    }).join('');
    return '<g class="contourSamples" pointer-events="none">'+
        group(b.contour_points,'#fff',2.25)+group(b.contour_holdout,'#ee9eff',3.3)+'</g>';
  }
  return {short,why,label,metrics,dimensions,samples};
})();
