// Human-capture additions are references, not policy-evaluation results.
(() => {
  const FILTER = '真人行走';
  const element = (id) => document.getElementById(id);
  const index = () => window.__PV_DATA?.index;
  const enabled = () => Boolean(index()?.local_walking);
  let originalHint = null;
  let datasetCache = null;

  function escape(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[c]);
  }

  function datasets() {
    return datasetCache ??= [...new Set((index()?.clips || [])
      .filter((clip) => clip.human_walking)
      .map((clip) => clip.source_dataset))];
  }

  function match(clip, filter) {
    if (!enabled()) return undefined;
    if (filter === FILTER) return Boolean(clip.human_walking);
    if (datasets().includes(filter)) {
      return Boolean(clip.human_walking && clip.source_dataset === filter);
    }
    // A reference-only clip is never counted as a policy success or failure.
    if (clip.reference_only) return filter === '全部';
    return undefined;
  }

  function row(clip) {
    if (!clip.reference_only) return null;
    return `
      <span class="clip-index">${clip.id + 1}</span>
      <span class="clip-name" title="${escape(clip.source_path)}">
        <span class="cat">${escape(clip.source_dataset)}</span>${escape(clip.name)}
      </span>
      <span class="clip-dur local-reference-label">参考 · ${(clip.frames / clip.fps).toFixed(1)}s</span>`;
  }

  function decorate(clip) {
    if (!enabled()) return false;
    const audit = element('mapping-audit');
    if (audit) {
      audit.hidden = clip.source_dataset !== 'CMU 69';
      audit.href = 'cmu69-compare.html?clip=' + encodeURIComponent(clip.local_walk_key || 'cmu69_01');
    }
    originalHint ??= element('hint').innerHTML;
    for (const id of ['ghost', 'align', 'side']) {
      element(id).disabled = Boolean(clip.reference_only);
    }
    if (!clip.reference_only) {
      element('hint').innerHTML = originalHint;
      return false;
    }
    element('clip-meta').textContent = [
      'GMR 重定向参考', clip.source_dataset,
      `${clip.fps} Hz`, `${clip.frames} 帧`,
      `${((clip.frames - 1) / clip.fps).toFixed(2)} 秒`,
    ].join(' · ');
    element('clip-source').textContent = clip.source_path;
    element('clip-source').title = clip.source_path;
    const badge = element('quality-badge');
    badge.className = 'badge local-reference';
    badge.textContent = '重定向参考';
    badge.title = '真人动捕重定向；这条动作尚无 30k 策略仿真结果。';
    const flags = element('clip-flags');
    flags.textContent = '';
    if (clip.source_dataset === '100STYLE Neutral') {
      const note = document.createElement('div');
      note.className = 'ev-line note';
      const gap = clip.geometry_checks?.minimum_foot_envelope_clearance_m;
      note.textContent = `100STYLE / Ian Mason · CC BY 4.0 · 已适配髋宽与脚部高度并检查鞋体避碰${gap !== undefined ? ' · 本段最小鞋体包络间距 ' + (gap*100).toFixed(1) + ' cm' : ''}`;
      flags.appendChild(note);
      if (clip.source_checks?.contains_mixed_transitions) {
        const mixed = document.createElement('div');
        mixed.className = 'ev-line note';
        mixed.textContent = 'TR1 完整混合过渡预览：含较快的过渡段，尚未筛成纯步行训练动作';
        flags.appendChild(mixed);
      }
    }
    if (clip.retarget_version >= 5) {
      const note = document.createElement('div');
      note.className = 'ev-line note';
      const gap = clip.geometry_checks?.minimum_foot_envelope_clearance_m;
      note.textContent = `CMU 脚距修正版 v5 · 已适配机器人髋宽并检查脚掌避碰${gap !== undefined ? ' · 本段最小鞋体包络间距 ' + (gap*100).toFixed(1) + ' cm' : ''}`;
      flags.appendChild(note);
    }
    for (const text of [
      '真人动捕重定向 · 未运行 30k 策略跟踪',
      '23 个活动关节；头部与手腕锁零，按本播放器 31 关节骨架显示',
    ]) {
      const note = document.createElement('div');
      note.className = 'ev-line note';
      note.textContent = text;
      flags.appendChild(note);
    }
    const checks = clip.retarget_checks;
    if (checks && checks.lowest_foot_collision_z_m < -0.01) {
      const note = document.createElement('div');
      note.className = 'ev-line note';
      note.textContent = `原始运动学结果：最大脚底穿地约 ${(-100 * checks.lowest_foot_collision_z_m).toFixed(1)} cm，需单独检查接触效果`;
      flags.appendChild(note);
    }
    element('hint').textContent = '左键旋转 · 右键平移 · 滚轮缩放 · 实色：真人行走的 GMR 重定向参考';
    return true;
  }

  function ready(data) {
    if (!enabled()) return;
    const additions = data.clips.filter((clip) => clip.reference_only).length;
    const original = data.clips.length - additions;
    const walking = data.clips.filter((clip) => clip.human_walking).length;
    document.title = '灵龙 2.1 · 30k 回放与真人行走';
    document.querySelector('.brand h1 span').textContent = '真人行走 / 30k 回放';
    element('run-name').textContent = '本机真人动捕 · 原 30k 回放保留';
    element('data-status').textContent = `${walking} 条真人行走 · ${additions} 条新增重定向参考 · 原 ${original} 条回放保留`;
    const search = element('search');
    search.placeholder = '搜索动作 / 来源 / 路径…';
  }

  window.__PV_LOCAL_WALKING = {
    filters: () => enabled() ? [FILTER, ...datasets()] : [],
    match, row, decorate, ready,
    defaultFilter: (params) => enabled() && !params.has('filter') && !params.has('clip'),
    defaultClip(params, clips) {
      if (!this.defaultFilter(params)) return null;
      return clips.find((clip) => clip.local_walk_key === 'bao007_walk')?.id ?? null;
    },
    filterName: FILTER,
  };
})();
