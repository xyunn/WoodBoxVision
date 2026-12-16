'use strict';

// Review is a separate, per-run record. No model judgement is pre-filled.
const reviews = (() => {
  document.body.insertAdjacentHTML('beforeend', `
    <dialog id="reviewDialog" aria-labelledby="reviewHeading">
      <div class="row titlebar">
        <h2 id="reviewHeading">人工复核</h2>
        <span id="reviewName"></span>
        <span class="spacer"></span>
        <button id="reviewClose" class="icon" aria-label="关闭复核">×</button>
      </div>
      <div class="reviewBody">
        <section>
          <div class="row reviewTools">
            <div class="row reviewModes" role="group" aria-label="复核视图">
              <button data-mode="compare">RGB + 3D</button>
              <button data-mode="orbit">交互 3D</button>
              <button data-mode="rgb">RGB</button>
              <button data-mode="cloud">点云投影</button>
              <button data-mode="original">原图</button>
            </div>
            <span class="spacer"></span>
            <label><input id="reviewRejected" type="checkbox"> 显示拒绝区域</label>
          </div>
          <div class="reviewViews">
            <div id="reviewImagePane">
              <h3>RGB 分割</h3>
              <div class="screen" id="reviewScreen">
                <img id="reviewImage" alt="当前帧箱面复核">
                <svg id="reviewOverlay"></svg>
              </div>
            </div>
            <div id="reviewCloudPane">
              <h3>整帧点云</h3>
              <div id="reviewOrbitSlot"></div>
            </div>
          </div>
          <p class="mini reviewGuide"><span id="reviewHint">在图像或点云上点击已定位箱面，可选中对应编号。</span>每个完整木箱只匹配一个正确框，重复框、跨箱框或明显错边记为误检。</p>
          <div id="reviewStats" aria-live="polite"></div>
        </section>
        <section class="reviewForm">
          <div class="row"><h3>已定位箱面</h3><span id="reviewCount" class="count"></span></div>
          <div id="reviewRows"></div>
          <label class="row reviewMissLabel">本帧漏掉的完整木箱
            <input id="reviewMissed" type="number" min="0" max="9999" step="1" inputmode="numeric" placeholder="待填">
          </label>
          <p class="mini">按实际木箱计数，包括被拒绝和没有候选的完整箱面。同一漏箱只计一次，没有漏箱请填 0。</p>
          <p class="mini">有不确定项或尚未填完的帧可以暂存，整帧暂不参与统计。</p>
        </section>
      </div>
      <div class="row reviewActions">
        <button id="reviewClear">清空本帧</button>
        <span id="reviewFeedback" role="status"></span>
        <span class="spacer"></span>
        <button id="reviewSave" class="primary">保存复核</button>
      </div>
    </dialog>`);

  const dialog = $('reviewDialog');
  const slot = $('reviewOrbitSlot');
  const modes = dialog.querySelectorAll('.reviewModes [data-mode]');
  const interactive = typeof cloudView.review === 'function';
  if (!interactive) {
    for (const b of modes) b.hidden = ['compare','orbit'].includes(b.dataset.mode);
  }
  const missed = $('reviewMissed');
  const feedback = $('reviewFeedback');
  const votes = {correct:'正确', false_positive:'误检', uncertain:'不确定'};
  const colors = {correct:'#37d49a', false_positive:'#ff8070', uncertain:'#ffbf37'};
  let frame, mode, active, saved, choices, busy = false, changed = false;

  function refresh() {
    $('reviewBtn').disabled = !detail;
    if (dialog.open && frame?.detail !== detail) dialog.close();
  }

  function selectPublished(key) {
    if (!frame || !dialog.open || !frame.poses.some(a => a.instance_id === key)) return;
    active = key;
    paint();
    $('reviewRows').querySelector('.selected')?.scrollIntoView({block:'nearest'});
  }

  function releaseCloud() {
    if (slot.contains($('orbit'))) cloudView.review(null);
  }

  function paint() {
    const compare = mode === 'compare';
    const orbit = compare || mode === 'orbit';
    dialog.classList.toggle('comparing',compare);
    $('reviewImagePane').hidden = mode === 'orbit';
    $('reviewCloudPane').hidden = !orbit;
    $('reviewHint').hidden = !orbit;
    const [height,width] = frame.detail.result.registration.working_shape;
    $('reviewScreen').style.aspectRatio = width+' / '+height;
    const cloud = mode === 'cloud';
    const src = frame.url + (cloud ? 'cloud.jpg' : 'rgb.jpg');
    const img = $('reviewImage');
    if (img.getAttribute('src') !== src) {
      $('reviewScreen').classList.add('loading');
      img.onload = () => $('reviewScreen').classList.remove('loading','unavailable');
      img.onerror = () => {
        $('reviewScreen').classList.remove('loading');
        $('reviewScreen').classList.add('unavailable');
      };
      img.src = src;
    }
    const svg = $('reviewOverlay');
    svg.setAttribute('viewBox',[0,0,width,height].join(' '));
    for (const b of modes) {
      b.setAttribute('aria-pressed',String(mode === b.dataset.mode));
    }
    $('reviewRejected').disabled = mode === 'original';
    const shapes = [], badges = [], used = [];
    for (const a of frame.records) {
      if (mode === 'original' || mode === 'orbit') break;
      const key = a.instance_id, valid = a.g.valid_pose_6d;
      if (!valid && !$('reviewRejected').checked) continue;
      const b = frame.detail.audit.boxes[key];
      const tip = cloud ? b.cloud : b.rgb;
      if (!tip) continue;
      const outlines = valid ? [cloud ? b.cloud_quad : a.g.body_corners] :
        (cloud ? b.cloud_paths : a.paths);
      const selected = key === active;
      const color = valid ? colors[choices[key]] || '#ebebeb' : '#ff8d77';
      const attr = valid ? 'data-box="'+esc(key)+'"' : 'stroke-dasharray="5 4" pointer-events="none"';
      shapes.push(shape(outlines || [],selected ? 'white' : color,selected ? .16 : .025,
        attr,selected ? 1.25 : .85));
      if (valid) {
        const status = {correct:0,uncertain:1,false_positive:2}[choices[key]];
        badges.push(fitBadge({...a,state:status},tip,width,height,used,selected,width/(compare ? 1140 : 1440)));
      }
    }
    svg.innerHTML = shapes.join('') + badges.join('');
    if (orbit && dialog.open) {
      const scope = frame;
      cloudView.review(slot,{
        active, choices, showRejected:$('reviewRejected').checked,
        onSelect:key => { if (scope === frame) selectPublished(key); }
      });
    } else {
      releaseCloud();
    }
    for (const row of $('reviewRows').children) {
      row.classList.toggle('selected',row.dataset.key === active);
      row.querySelector('.reviewTarget')?.setAttribute('aria-pressed',String(row.dataset.key === active));
      for (const b of row.querySelectorAll('[data-vote]')) {
        b.setAttribute('aria-pressed',String(choices[row.dataset.key] === b.dataset.vote));
      }
    }
  }

  function drawForm() {
    choices = {...saved.labels};
    missed.value = saved.missed ?? '';
    $('reviewCount').textContent = frame.poses.length;
    $('reviewRows').innerHTML = frame.poses.map(a =>
      '<div class="row reviewRow" data-key="'+esc(a.instance_id)+'">'+
        '<button class="reviewTarget" aria-label="定位木箱 '+id(a)+'">#'+id(a)+'</button>'+
        Object.entries(votes).map(([v,name]) =>
          '<button data-vote="'+v+'" aria-label="木箱 '+id(a)+' '+name+'">'+name+'</button>'
        ).join('')+'</div>'
    ).join('') || '<p class="mini">本帧未输出箱面，请对照原图和点云填写漏箱数。</p>';
    // Recreated vote buttons must follow the current request lock.
    lock(busy);
    paint();
  }

  function lock(value) {
    busy = value;
    $('reviewSave').disabled = value || !saved;
    $('reviewClear').disabled = value || !saved?.saved;
    $('reviewClose').disabled = value;
    missed.disabled = value || !saved;
    for (const b of $('reviewRows').querySelectorAll('button')) b.disabled = value;
  }

  async function summarize(scope) {
    try {
      const data = await api('reviews/'+scope.run+'/summary','POST',{frames:scope.visible});
      if (scope !== frame) return;
      const percent = n => n == null ? '—' : pct(n);
      $('reviewStats').innerHTML = `
        <div class="row"><h3>筛选范围内的箱面识别</h3><span class="spacer"></span>
          <span class="mini">复核完成 ${data.complete} / ${data.frames} 帧 · 暂存 ${data.drafts} 帧</span>
        </div>
        <div class="reviewNumbers">
          <div>精确率<b>${percent(data.precision)}</b></div>
          <div>召回率<b>${percent(data.recall)}</b></div>
          <div>正确<b>${data.tp}</b></div>
          <div>误检<b>${data.fp}</b></div>
          <div>漏箱<b>${data.fn}</b></div>
        </div>
        <p class="mini">精确率按正确框占全部判定框的比例计算，召回率按正确框占完整木箱总数的比例计算。仅统计已完成的人工复核，位姿精度需另行测量。</p>`;
    } catch (error) {
      if (scope === frame) $('reviewStats').textContent = '统计读取失败，'+error.message;
    }
  }

  async function open() {
    if (!current || !detail || dialog.open) return;
    const scope = frame = {
      url:link(''), run:batch.id, detail, records,
      poses:records.filter(a=>a.g.valid_pose_6d),
      endpoint:'review/'+batch.id+'/'+current.i,
      visible:visible.map(r=>r.i)
    };
    active = focus?.g.valid_pose_6d ? focus.instance_id : scope.poses[0]?.instance_id;
    saved = null;
    choices = {};
    changed = false;
    mode = interactive ? 'compare' : 'rgb';
    $('reviewName').textContent = current.name;
    $('reviewRejected').checked = false;
    $('reviewStats').textContent = '正在统计…';
    $('reviewRows').replaceChildren();
    $('reviewCount').textContent = '…';
    missed.value = '';
    feedback.textContent = '正在读取复核记录…';
    lock(true);
    dialog.showModal();
    dialog.scrollTop = 0;
    paint();
    try {
      const record = await api(scope.endpoint);
      if (scope !== frame) return;
      if (record.published.length !== scope.poses.length ||
          scope.poses.some(a=>!record.published.includes(a.instance_id))) {
        throw Error('箱面结果已修改，请刷新页面。');
      }
      saved = record;
      drawForm();
      feedback.textContent = saved.stale ? '本帧结果已更新，请重新复核。' :
        saved.complete ? '复核完成' : saved.saved ? '已暂存' : '';
      await summarize(scope);
    } catch (error) {
      if (scope === frame) feedback.textContent = error.message;
    } finally {
      if (scope === frame) lock(false);
    }
  }

  async function save(clear) {
    if (!saved || busy) return;
    if (clear && !confirm('确认清空本帧的人工复核记录？')) return;
    if (!clear && !missed.reportValidity()) return;
    const scope = frame;
    const body = {revision:saved.revision};
    if (!clear) {
      body.labels = choices;
      body.missed = missed.value === '' ? null : missed.valueAsNumber;
    }
    lock(true);
    feedback.textContent = '正在保存…';
    try {
      const record = await api(scope.endpoint,clear?'DELETE':'PUT',body);
      if (scope !== frame) return;
      saved = record;
      changed = false;
      drawForm();
      feedback.textContent = clear ? '已清空' : saved.complete ? '已保存，计入统计' : '已暂存，待复核';
      await summarize(scope);
    } catch (error) {
      if (scope === frame) feedback.textContent = error.message;
    } finally {
      if (scope === frame) lock(false);
    }
  }

  function dirty() {
    changed = true;
    feedback.textContent = '尚未保存';
  }

  $('reviewRows').onclick = event => {
    const row = event.target.closest('[data-key]');
    if (!row || busy) return;
    active = row.dataset.key;
    if (mode === 'original') mode = 'rgb';
    const choice = event.target.closest('[data-vote]')?.dataset.vote;
    if (choice) {
      if (choices[active] === choice) delete choices[active];
      else choices[active] = choice;
      dirty();
    }
    paint();
  };
  $('reviewOverlay').onclick = event => {
    const hit = event.target.closest('[data-box],[data-mask]');
    if (!hit) return;
    selectPublished(hit.dataset.box || 'box_'+hit.dataset.mask);
  };
  $('reviewRejected').onchange = paint;
  for (const b of modes) {
    b.onclick = () => {mode=b.dataset.mode;paint()};
  }
  missed.oninput = dirty;
  $('reviewBtn').onclick = open;
  $('reviewSave').onclick = () => save(false);
  $('reviewClear').onclick = () => save(true);
  $('reviewClose').onclick = () => {
    if (!busy && (!changed || confirm('放弃本帧尚未保存的修改？'))) dialog.close();
  };
  dialog.oncancel = event => {event.preventDefault();$('reviewClose').click()};
  dialog.onclose = () => {
    frame = null;
    releaseCloud();
  };
  refresh();
  return {refresh};
})();

