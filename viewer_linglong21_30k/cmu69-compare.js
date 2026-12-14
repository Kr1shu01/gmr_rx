/* Offline 40 Hz source / IK target / FK comparison. No videos or networking. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const report = window.__CMU_AUDIT;
  const colors = ['#c4ccd6', '#77b9ef', '#eca864', '#9bd2ae'];
  const edges = [[6,0],[0,1],[1,2],[6,3],[3,4],[4,5],[6,7],[7,8],[8,9],[9,10],[7,11],[11,12],[12,13],[0,3],[8,11]];
  const cm = n => n.toFixed(1) + ' cm';
  let meta, values, frame=0, running=false, last=0, clock=0, generation=0;
  const cache = new Map();
  const inflight = new Map();
  window.__cmuAuditClip = async (key, n, b64) => {
    try {
      const bin=atob(b64), bytes=Uint8Array.from(bin,c=>c.charCodeAt(0));
      const buf=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
      const data=new Float32Array(buf);
      const m=report.clips.find(c=>c.key===key);
      if(data.length!==n*m.stride) throw Error('帧数据长度不匹配');
      cache.set(key,data);inflight.get(key)?.resolve(data);
    } catch(error) {inflight.get(key)?.reject(error);}
    inflight.delete(key);
  };
  function load(key) {
    if(cache.has(key))return Promise.resolve(cache.get(key));
    if(inflight.has(key))return inflight.get(key).promise;
    let resolve,reject;
    const promise=new Promise((a,b)=>{resolve=a;reject=b;});
    inflight.set(key,{promise,resolve,reject});
    const script=document.createElement('script');script.src='data/cmu69_audit/'+key+'.js'+(report.fix_revision?'?v='+encodeURIComponent(report.fix_revision):'');
    script.onload=()=>script.remove();script.onerror=()=>{script.remove();inflight.delete(key);reject(Error('无法读取动作文件'));};
    document.head.appendChild(script);return promise;
  }
  function candidate(){return $('variant').value==='candidate'&&Boolean(meta?.candidate);}
  function stats(){
    const trial=candidate();
    const installed=meta.candidate?.installed_in_main_viewer;
    $('raw-width').textContent=cm(meta.source_lateral_cm.median);
    $('target-width').textContent=cm((trial&&meta.candidate.target_lateral_cm?meta.candidate.target_lateral_cm:meta.scaled_target_lateral_cm).median);
    $('robot-width').textContent=cm((trial?meta.candidate.robot_lateral_cm:meta.robot_lateral_cm).median);
    $('robot-detail').textContent=trial?(installed?'脚距修正版 v5，已更新主播放器':'独立修正试算，未替换原数据'):'修复前映射的实际 FK';
    $('hip-width').textContent=meta.source_hip_span_cm.median.toFixed(1)+' → '+(trial&&meta.candidate.robot_hip_span_cm?meta.candidate.robot_hip_span_cm:meta.robot_hip_span_cm).median.toFixed(1)+' cm';
    $('warning').textContent=meta.near_hip_roll_limit?'修复前异常：此片段髋 roll 曾超过 60°；切换修复后结果可查看已消除的异常姿态。':'';
    $('trial-note').textContent=installed?'修复后：每腿目标向外补偿 '+meta.candidate.lateral_target_shift_per_leg_cm.toFixed(2)+' cm，初始化朝向，加入脚掌外包络避碰、足底约束和逐帧关节变化约束。已安装到主播放器。':(meta.candidate?'此片段有独立修正试算。':'此片段尚无修正试算。');
    $('robot-heading').textContent=trial?(installed?'灵龙 23 DoF · 已修复 v5':'灵龙 23 DoF · 修正试算'):'灵龙 23 DoF · 修复前';
    $('robot-heading').className=trial?'trial':'robot';
    $('error-metric').textContent=trial&&installed?'修复后相对髋宽补偿目标：双踝三维 RMSE '+cm(meta.candidate.ankle_target_rmse_cm)+'；保守鞋体包络整段最小间距 '+cm(meta.candidate.geometry_checks.minimum_foot_envelope_clearance_m*100)+'。':'修复前相对原 IK 目标：双踝三维 RMSE '+cm(meta.ankle_target_rmse_cm)+'；横向间距平均偏差 '+(meta.width_bias_vs_scaled_cm>=0?'+':'')+cm(meta.width_bias_vs_scaled_cm)+'。误差小只表示跟随目标好，不代表目标已适配机器人髋宽。';
  }
  function canvas(id){
    const el=$(id),ratio=devicePixelRatio||1,w=el.clientWidth,h=el.clientHeight;
    if(el.width!==Math.round(w*ratio)||el.height!==Math.round(h*ratio)){el.width=Math.round(w*ratio);el.height=Math.round(h*ratio);}
    const ctx=el.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);return {ctx,w,h};
  }
  function read(offset,index=frame){return values.subarray(index*meta.stride+offset,index*meta.stride+offset+42);}
  function skeleton(id,offset,color,ghost){
    const {ctx,w,h}=canvas(id),view=$('view').value;
    const scale=Math.min((h-45)/1.9,w/1.65);
    const project=(p,i)=>{const x=view==='side'?p[i]:p[i+1],z=view==='top'?1.05-p[i]:p[i+2];return [w/2+x*scale,h-25-z*scale];};
    ctx.strokeStyle='#293443';ctx.lineWidth=1;ctx.fillStyle='#8a9aaf';ctx.font='11px system-ui';
    for(let z=0;z<=1.8;z+=.3){const y=h-25-z*scale;ctx.beginPath();ctx.moveTo(20,y);ctx.lineTo(w-10,y);ctx.stroke();ctx.fillText((z*100).toFixed(0),2,y-3);}
    ctx.fillText(view==='top'?'前后 / 横向（同一米制比例）':'高度 cm',22,15);
    const draw=(p,col,thin)=>{
      ctx.strokeStyle=col;ctx.fillStyle=col;ctx.lineWidth=thin?1.3:4;
      for(const [a,b] of edges){const x=project(p,a*3),y=project(p,b*3);ctx.beginPath();ctx.moveTo(...x);ctx.lineTo(...y);ctx.stroke();}
      for(let i=0;i<14;i++){const pt=project(p,i*3);ctx.beginPath();ctx.arc(...pt,thin?2:4,0,Math.PI*2);ctx.fill();}
      for(const i of [2,5]){const pt=project(p,i*3);ctx.fillText(i===2?'L 踝':'R 踝',pt[0]+6,pt[1]+(i===2?-6:12));}
      if(view==='front'){const a=project(p,6),b=project(p,15);ctx.setLineDash([3,3]);ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(a[0],h-10);ctx.lineTo(b[0],h-10);ctx.stroke();ctx.setLineDash([]);}
    };
    if(ghost)draw(read(candidate()&&meta.adapted_target_offset!==undefined?meta.adapted_target_offset:42),colors[1],true);
    draw(read(offset),color,false);
  }
  function chart(){
    const {ctx,w,h}=canvas('chart'),pad={l:54,r:15,t:25,b:32},cw=w-pad.l-pad.r,ch=h-pad.t-pad.b;
    let low=-10,high=45;
    const targetColumn=candidate()&&meta.adapted_target_width_column!==undefined?meta.adapted_target_width_column:127;
    for(let i=0;i<meta.frames;i++)for(const col of [126,targetColumn,128,...(meta.candidate?[173]:[])]){const v=values[i*meta.stride+col];low=Math.min(low,v-2);high=Math.max(high,v+2);}
    low=Math.floor(low/10)*10;high=Math.ceil(high/10)*10;
    const y=v=>pad.t+(high-v)/(high-low)*ch;
    ctx.fillStyle='#aab8cb';ctx.font='11px system-ui';ctx.fillText('双踝横向间距（cm）',pad.l,14);
    for(let tick=low;tick<=high;tick+=10){ctx.strokeStyle=tick===0?'#61728a':'#2a3543';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(pad.l,y(tick));ctx.lineTo(w-pad.r,y(tick));ctx.stroke();ctx.fillText(String(tick),15,y(tick)+4);}
    for(let tick=0;tick<=4;tick++){const x=pad.l+tick/4*cw;ctx.fillText((tick/4*meta.duration_s).toFixed(1)+'s',x-9,h-8);}
    const columns=[126,targetColumn,128,...(meta.candidate?[173]:[])];
    columns.forEach((col,j)=>{ctx.strokeStyle=colors[j];ctx.lineWidth=1.5;ctx.beginPath();for(let i=0;i<meta.frames;i++){const x=pad.l+i/(meta.frames-1)*cw,v=y(values[i*meta.stride+col]);i?ctx.lineTo(x,v):ctx.moveTo(x,v);}ctx.stroke();});
    const x=pad.l+frame/(meta.frames-1)*cw;ctx.strokeStyle='#e5eaf0';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,pad.t);ctx.lineTo(x,pad.t+ch);ctx.stroke();
    return {pad,cw};
  }
  function draw(){
    if(!values)return;
    skeleton('human',0,colors[0],false);
    skeleton('robot',candidate()?131:84,colors[candidate()?3:2],$('ghost').checked);
    chart();$('frame').value=frame;
    $('time').textContent=(frame/40).toFixed(2)+' / '+meta.duration_s.toFixed(2)+' s';
    const base=frame*meta.stride;
    const targetColumn=candidate()&&meta.adapted_target_width_column!==undefined?meta.adapted_target_width_column:127;
    $('live').textContent='当前帧：真人 '+cm(values[base+126])+'；当前所选 IK 目标 '+cm(values[base+targetColumn])+'；修复前机器人 '+cm(values[base+128])+(meta.candidate?'；修复后 '+cm(values[base+173]):'')+'。';
  }
  async function select(){
    const token=++generation;running=false;$('play').textContent='播放';values=null;$('error').textContent='正在读取…';
    meta=report.clips.find(c=>c.key===$('clip').value);
    try{const data=await load(meta.key);if(token!==generation)return;values=data;frame=0;clock=0;$('frame').max=meta.frames-1;$('error').textContent='';
      $('variant').options[1].disabled=!meta.candidate;if(!meta.candidate)$('variant').value='original';stats();draw();
      history.replaceState(null,'','?clip='+encodeURIComponent(meta.key));
    }catch(error){$('error').textContent=error.message;}
  }
  for(const c of report.clips){const option=document.createElement('option');option.value=c.key;option.textContent='69_'+String(c.number).padStart(2,'0')+(c.near_hip_roll_limit?' · 曾有髋部异常':'')+(c.candidate?.installed_in_main_viewer?' · 已修复':c.candidate?' · 有修正试算':'');$('clip').appendChild(option);}
  const requested=new URLSearchParams(location.search).get('clip');
  if(report.clips.some(c=>c.key===requested))$('clip').value=requested;
  $('clip').onchange=select;$('view').onchange=draw;$('ghost').onchange=draw;
  $('variant').onchange=()=>{stats();draw();};
  $('frame').oninput=()=>{frame=Number($('frame').value);clock=frame;running=false;$('play').textContent='播放';draw();};
  $('play').onclick=()=>{if(!values)return;running=!running;clock=frame;last=performance.now();$('play').textContent=running?'暂停':'播放';};
  $('chart').onclick=event=>{if(!values)return;const box=$('chart').getBoundingClientRect(),{pad,cw}=chart();frame=Math.max(0,Math.min(meta.frames-1,Math.round((event.clientX-box.left-pad.l)/cw*(meta.frames-1))));clock=frame;draw();};
  window.addEventListener('resize',draw);
  function tick(now){if(running&&values){clock+=(now-last)/1000*40*Number($('speed').value);if(clock>=meta.frames)clock%=meta.frames;const next=Math.floor(clock);if(next!==frame){frame=next;draw();}}last=now;requestAnimationFrame(tick);}
  requestAnimationFrame(tick);select();
})();
