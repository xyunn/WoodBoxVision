'use strict';

// Scene annotations describe entire frames. They never change a candidate's geometry.
const scenes = (() => {
  const host = $('sceneFilter');
  const tags = $('sceneTags');
  const dialog = document.createElement('dialog');
  dialog.id = 'sceneDialog';
  dialog.setAttribute('aria-labelledby', 'sceneTitle');
  dialog.innerHTML = `
    <div class="row titlebar">
      <h2 id="sceneTitle">场景分类</h2>
      <span class="spacer"></span>
      <select id="sceneMode" aria-label="多选匹配规则">
        <option value="any">符合任一项</option>
        <option value="all">同时符合所选项</option>
      </select>
      <button type="button" class="icon" id="closeScenes" aria-label="关闭场景筛选">×</button>
    </div>
    <div class="scene-toolbar">
      <div class="scene-switch" role="group" aria-label="分类依据">
        <button id="sceneNotes" type="button" aria-pressed="true">现场分类</button>
        <button id="sceneFolders" type="button" aria-pressed="false">文件夹分类</button>
      </div>
      <label id="unclassifiedRow"><input id="unknownScene" type="checkbox"><span></span></label>
    </div>
    <div class="scene-scroll">
      <table aria-label="各场景下的帧数与输出数量">
        <thead><tr><th>分类</th><th id="sceneFrames">帧数</th><th>位姿数</th><th>参考点对</th></tr></thead>
        <tbody id="sceneRows"></tbody>
      </table>
    </div>
    <div class="row scene-actions">
      <button type="button" id="clearScenes">清空选择</button>
      <span class="spacer"></span>
      <button type="button" id="applyScenes" class="primary" aria-live="polite">应用筛选</button>
    </div>`;
  document.body.append(dialog);
  host.innerHTML = `
    <button id="openScenes" type="button" aria-haspopup="dialog" aria-controls="sceneDialog">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="1.7" aria-hidden="true">
        <path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2.3"/><circle cx="15" cy="17" r="2.3"/>
      </svg>
      <span id="sceneChoice">全部分类</span>
      <span id="sceneCount"></span>
    </button>
    <button type="button" class="plain" id="removeScenes" aria-label="取消场景筛选" hidden>×</button>`;

  const empty = () => ({ folders:false, ids:[], all:false });
  let active = empty(), draft = empty(), frames = [];
  let requested = new URLSearchParams(location.search).get('scenes');

  function labels(row, folders) {
    if (folders) return row.folder_scenes || [];
    return row.scenes?.length ? row.scenes : [0];
  }

  function accepts(row, state) {
    const ids = labels(row, state.folders);
    if (!state.ids.length) return !state.folders || ids.length > 0;
    return state.all ? state.ids.every(id => ids.includes(id)) : state.ids.some(id => ids.includes(id));
  }

  function matches(row) {
    return accepts(row, active);
  }

  // Display folder order without changing the IDs used for matching frames.
  function displayNumber(id, folders) {
    if (!folders) return id;
    const index = batch.scene_folders.findIndex(entry => entry.id === id);
    return index < 0 ? id : index + 1;
  }

  function name(id, folders) {
    if (id === 0) return '未分类';
    if (id === 13 && !folders) return '有铁丝';
    return folders ? batch.scene_folders.find(entry => entry.id === id).name : batch.scenes[id];
  }

  function counts(rows) {
    const done = rows.filter(r => r.poses != null && !r.error);
    const total = key => done.length
      ? done.reduce((sum, row) => sum + (row[key] ?? 0), 0).toLocaleString()
      : '—';
    return [rows.length, total('poses'), total('refs')];
  }

  function updatePreview() {
    draft.all = $('sceneMode').value === 'all';
    const total = frames.filter(r => accepts(r, draft)).length;
    $('applyScenes').textContent = '应用 · ' + total + ' 帧';
    $('applyScenes').disabled = total === 0;
    $('clearScenes').disabled = !draft.ids.length && (!draft.folders || batch.folder_only);
    $('sceneMode').disabled = draft.ids.length < 2;
  }

  function renderRows() {
    const folders = draft.folders;
    dialog.querySelector('.scene-toolbar').hidden = !!batch.folder_only;
    const ids = folders ? batch.scene_folders.map(entry => entry.id) :
      Object.keys(batch.scenes).map(Number).sort((a, b) => a - b);
    $('sceneNotes').setAttribute('aria-pressed',String(!folders));
    $('sceneFolders').setAttribute('aria-pressed',String(folders));
    const split = batch.folder_only && !cam;
    dialog.classList.toggle('camera-split',split);
    dialog.querySelectorAll('th.perCamera').forEach(th=>th.remove());
    if(split) $('sceneFrames').insertAdjacentHTML('beforebegin',
      '<th class="perCamera">435Le</th><th class="perCamera">Femto Bolt</th>');
    $('sceneFrames').textContent=split?'合计帧数':'帧数';
    const tagged = frames.filter(r => r.scenes?.length).length;
    $('unclassifiedRow').hidden = folders;
    $('unclassifiedRow').querySelector('span').textContent = '未分类 ' + (frames.length-tagged) + ' 帧';
    $('unknownScene').checked = !folders && draft.ids.includes(0);
    $('unknownScene').disabled = tagged === frames.length && !$('unknownScene').checked;
    $('sceneRows').innerHTML = ids.map(id => {
      const group=frames.filter(r => labels(r,folders).includes(id));
      const [n,poses,refs] = counts(group);
      const cameraCells=split ? ['435le','FemtoBolt'].map(key=>
        '<td class="perCamera">'+group.filter(r=>r.cam===key).length+'</td>').join('') : '';
      const checked = draft.ids.includes(id);
      const desc = esc(name(id, folders));
      return `<tr class="${!n ? 'no-sample' : ''}">
        <td><label><input type="checkbox" value="${id}" ${checked ? 'checked' : ''} ${!n && !checked ? 'disabled' : ''}>
          <span class="scene-id">${displayNumber(id, folders)}</span><span class="scene-label">${desc}</span></label></td>
        ${cameraCells}<td>${n}</td><td>${poses}</td><td>${refs}</td>
      </tr>`;
    }).join('');
    updatePreview();
  }

  function update() {
    host.hidden = !batch?.scenes || !Object.keys(batch.scenes).length;
    if (host.hidden) return;
    const unique = new Map();
    for (const item of batch.items) {
      if (cam && cam !== item.cam) continue;
      const key = item.cam + '/' + (item.key || item.i);
      if (!unique.has(key)) unique.set(key, item);
    }
    frames = [...unique.values()];
    if(batch.folder_only) active.folders=true;
    const ids = active.ids;
    const summary = ids.length > 1
      ? (active.all ? '同时匹配 ' : '任意匹配 ') + ids.length + ' 项'
      : ids.length ? (ids[0] ? displayNumber(ids[0], active.folders)+' · ' : '') + name(ids[0], active.folders)
      : '全部分类';
    $('sceneChoice').textContent = summary;
    $('sceneCount').textContent = frames.filter(matches).length + ' 帧';
    $('openScenes').title = ids.length ? ids.map(id=>name(id,active.folders)).join('、') : '场景分类';
    $('removeScenes').hidden = !ids.length && (!active.folders || batch.folder_only);
    if (dialog.open) renderRows();
    if (requested==='all'||requested==='folders') {
      const folders = requested==='folders';
      requested = null;
      openDialog(folders);
    }
  }

  function reset() {
    active=empty();
    draft=empty();
    frames=[];
    if (dialog.open) dialog.close();
    tags.replaceChildren();
    host.hidden = true;
  }

  function frame(row) {
    tags.replaceChildren();
    if (!batch?.scenes || !Object.keys(batch.scenes).length) return;
    const { folders } = active;
    const ids = [...new Set(labels(row, folders))].filter(id => id !== 0);
    if (!ids.length) {
      tags.textContent = '未分类';
      return;
    }
    ids.sort((a,b) => displayNumber(a, folders) - displayNumber(b, folders));
    tags.innerHTML = ids.map(id =>
      '<span class="scene-tag">' + displayNumber(id, folders) + ' · ' + esc(name(id, folders)) + '</span>'
    ).join('');
  }

  function openDialog(folders=active.folders) {
    draft = {...active,folders:batch.folder_only || folders,ids:active.ids.slice()};
    $('sceneMode').value = draft.all ? 'all' : 'any';
    renderRows();
    dialog.showModal();
    dialog.querySelector('.scene-scroll').scrollTop = 0;
  }

  function switchView(folders) {
    if (batch.folder_only || draft.folders === folders) return;
    draft.folders = folders;
    if (folders) draft.ids = draft.ids.filter(id=>batch.scene_folders.some(entry=>entry.id===id));
    renderRows();
    dialog.querySelector('.scene-scroll').scrollTop = 0;
  }

  $('openScenes').onclick = () => openDialog();
  $('sceneNotes').onclick = () => switchView(false);
  $('sceneFolders').onclick = () => switchView(true);
  $('closeScenes').onclick = () => dialog.close();
  $('sceneMode').onchange = updatePreview;
  $('unknownScene').onchange = () => {
    draft.ids = $('unknownScene').checked ? [0] : [];
    renderRows();
  };
  $('sceneRows').onchange = () => {
    $('unknownScene').checked=false;
    draft.ids = [...$('sceneRows').querySelectorAll('input:checked')].map(input => Number(input.value));
    updatePreview();
  };
  $('clearScenes').onclick = () => {
    draft={...empty(),folders:!!batch.folder_only};
    $('sceneMode').value='any';
    renderRows();
  };
  function apply(state) {
    active = state;
    if (dialog.open) dialog.close();
    filter();
    if (current) frame(current);
  }
  $('removeScenes').onclick = () => apply(empty());
  $('applyScenes').onclick = () => apply({...draft,ids:draft.ids.slice()});
  reset();
  return { matches, update, frame, reset };
})();
