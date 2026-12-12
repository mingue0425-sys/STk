/* UI: 탭(해부/동작/부상 사전/내 기록), 목록, 정보 카드, 부상 기록(localStorage) */
"use strict";
(function(){
const $=s=>document.querySelector(s);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const BY=Object.fromEntries(STRUCT.map(s=>[s.id,s]));
const short=n=>n.replace(/\s*\(.*$/,'');
const LAYNAME={bone:'골격',lig:'인대',nerve:'신경',muscle:'근육'};
const LAYERS=['bone','lig','nerve','muscle'];
const LAYBOX={bone:'#t-bone',lig:'#t-lig',nerve:'#t-nerve',muscle:'#t-muscle'};
const SIDEKO={L:'왼쪽',R:'오른쪽',B:'양쪽',M:'정중앙'};
const LVCOL={1:'var(--l1)',2:'var(--l2)',3:'var(--l3)'};
const LVNAME={1:'낮음',2:'중간',3:'높음'};
const STATUS={acute:'급성기',recovering:'회복기',returning:'복귀 훈련',healed:'완치'};
const STAGE_TXT={
  acute:'보호·휴식 단계. 통증을 만드는 동작과 접촉 훈련은 쉬고, 진단과 붓기·통증 관리를 우선합니다(의료진 지시가 우선).',
  recovering:'통증 없는 범위에서 가동성과 근력을 회복하는 단계. 다른 부위 컨디셔닝은 이어가되, 해당 부위에 부하가 큰 동작은 피합니다.',
  returning:'비접촉 기술 훈련 → 가벼운 드릴 → 제한적 스파링 순으로 단계적으로 올립니다. 통증·붓기가 다시 생기면 한 단계 되돌립니다.',
  healed:'정상 훈련 복귀 상태. 재발 방지를 위한 컨디셔닝과 위험 동작의 기술 점검을 이어갑니다.'};
const TYPES=['인대 염좌·파열','골절','탈구·불안정','타박·멍','근육·힘줄','신경 증상(저림·마비)','뇌진탕','염증·과사용','기타'];
const CATS=['머리·목','어깨·팔','손·손목','몸통','골반·고관절','무릎','다리·발'];
const DISC='<div class="disc">※ 교육용 개략도와 일반 정보입니다. 위치·경로는 단순화되어 있으며 개인차가 있습니다. 진단·치료·복귀 판단을 대신할 수 없으니 부상이 의심되면 스포츠의학 전문의 등 의료진과 상담하세요. 기록은 이 브라우저에만 저장됩니다.</div>';

/* ---------- 상태 ---------- */
let tab='anat',selId=null,selSide=null,poseId=null,guideId=null;
let q='',poseSport='전체',guideCat='전체',guideSport='전체',logSel=null,confirmDel=null;
const KEY='anat3d.injuries.v1';
let LOG=[];
try{LOG=JSON.parse(localStorage.getItem(KEY)||'[]');if(!Array.isArray(LOG))LOG=[];}catch(e){LOG=[];}
const saveLog=()=>{try{localStorage.setItem(KEY,JSON.stringify(LOG));}catch(e){}};
const today=()=>new Date().toISOString().slice(0,10);
const form={struct:'acl',side:'L',type:TYPES[0],severity:2,date:today(),status:'acute',cause:'',note:''};
const sideOK=(a,b)=>a==='B'||b==='B'||a===b||a==='M'||b==='M';
const activeLog=()=>LOG.filter(i=>i.status!=='healed');
const injName=i=>`${SIDEKO[i.side]&&i.side!=='M'?SIDEKO[i.side]+' ':''}${short(BY[i.struct]?BY[i.struct].ko:i.struct)}`;

/* ---------- 3D 연결 ---------- */
E3.init($('#c'),{
  pick:(h)=>{
    if(!h){if(selId)selectStruct(null);return;}
    if(tab==='log'){form.struct=h.id;form.side=h.side==='M'?'M':h.side;renderLeftTop();}
    selectStruct(h.id,{side:h.side});
  },
  hover:(h,e)=>{
    const t=$('#tip');if(!h||e.pointerType==='touch'){t.style.display='none';return;}
    const s=BY[h.id];t.textContent=(h.side&&h.side!=='M'?(h.side==='L'?'왼 ':'오른 '):'')+short(s.ko);
    t.style.display='block';t.style.left=(e.clientX+14)+'px';t.style.top=(e.clientY+14)+'px';
  }
});
E3.setInjuries(LOG.map(i=>({...i})));

function stressMap(){
  const m={};
  if(tab==='pose'&&poseId){POSE_BY[poseId].stress.forEach(([id,side,lv])=>{const k=id+':'+side;m[k]=Math.max(m[k]||0,lv);});return m;}
  if(tab==='guide'&&guideId){INJ_BY[guideId].structs.forEach(([id,side],i)=>{m[id+':'+side]=Math.max(m[id+':'+side]||0,i===0?3:2);});return m;}
  return null;
}
function refresh3D(){E3.setStress(stressMap());E3.select(selId);syncMarkers();}
function syncMarkers(){E3.setInjuries(LOG.map(i=>({...i})));}

/* ---------- 선택 ---------- */
function ensureLayer(id){
  const l=BY[id]&&BY[id].layer,cb=l&&$(LAYBOX[l]);
  if(cb&&!cb.checked){cb.checked=true;E3.setLayer(l,true);}
}
function selectStruct(id,o={}){
  selId=id;selSide=o.side||null;if(id)ensureLayer(id);
  E3.select(id);
  if(id&&o.focus)E3.focus(id,o.side&&o.side!=='M'?o.side:undefined);
  renderRight();markList();
  try{const h=id?id:poseId&&tab==='pose'?'pose-'+poseId:'';if(('#'+h)!==location.hash&&(h||location.hash))history.replaceState(null,'',h?'#'+h:location.pathname+location.search);}catch(e){}
}
function selectPose(id){
  poseId=id;const p=POSE_BY[id];
  selId=null;E3.select(null);
  if(id){E3.setPose(p.pose,true,{view:p.view});}else{E3.setPose({},true,{view:'front'});}
  refresh3D();renderRight();markList();renderPosebar();
}
function selectGuide(id){
  guideId=id;selId=null;E3.select(null);refresh3D();renderRight();markList();
  if(id){const ss=INJ_BY[id].structs;E3.focusMany(ss.map(s=>s[0]));}
}
function setTab(t){
  tab=t;confirmDel=null;
  if(t!=='pose'&&poseId){poseId=null;E3.setPose({},true,{view:'front'});}
  document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on',b.dataset.tab===t));
  const rw=$('#realwrap');rw.hidden=t!=='real';
  if(t==='real'){const f=$('#realframe');if(!f.getAttribute('src'))f.src='https://sketchfab.com/models/337822a2d4bb43358c653dcf425e28ec/embed?autostart=0&transparent=1&ui_infos=0&ui_start=0&scrollwheel=1';}
  refresh3D();renderLeftTop();renderList();renderRight();renderPosebar();
}

/* ---------- 왼쪽 패널 ---------- */
function renderLeftTop(){
  const L=$('#left');
  if(!L.querySelector('#lt')){L.innerHTML='<div id="lt"></div><div id="list"></div>';}
  const lt=$('#lt');
  if(tab==='real'){
    lt.innerHTML='<div class="sec"><h3>실사 골격 3D</h3><p style="color:var(--mut);font-size:12.5px;margin:0">Artec 3D가 3D 스캔으로 만든 고해상도 인체 골격 모델입니다. 드래그로 회전, 휠로 확대하며 실제 뼈의 형태를 살펴보세요.<br><br>이 모델은 외부(Sketchfab) 뷰어라서 인대·신경 표시, 자세 취하기, 부상 마커와는 연동되지 않습니다. 그 기능은 ①~④ 탭의 자체 3D 모델에서 쓰세요.</p></div>';
  }else if(tab==='anat'){
    lt.innerHTML=`<div class="sec"><h3>이름으로 찾기</h3><input class="srch" id="q" type="search" placeholder="예: 정중신경, 십자인대, 대퇴골…" autocomplete="off" value="${esc(q)}"></div>`;
  }else if(tab==='pose'){
    lt.innerHTML=`<div class="sec"><h3>종목별 동작</h3><div class="chips" id="chips-pose">${['전체',...POSE_SPORTS].map(s=>`<button class="chip${s===poseSport?' on':''}" data-ps="${s}">${s}</button>`).join('')}</div>
    <p style="color:var(--mut);font-size:12px;margin:8px 0 0">동작을 누르면 3D 모델이 그 자세를 취하고, 부하가 걸리는 뼈·인대·신경·근육이 <b style="color:var(--l2)">노랑~빨강</b>으로 표시됩니다.</p></div>`;
  }else if(tab==='guide'){
    lt.innerHTML=`<div class="sec"><h3>부상 사전 (격투기 빈발 부상)</h3><input class="srch" id="q" type="search" placeholder="예: 십자인대, 갈비뼈, 어깨, 힐훅…" autocomplete="off" value="${esc(q)}">
    <div class="chips">${['전체',...CATS].map(s=>`<button class="chip${s===guideCat?' on':''}" data-gc="${s}">${s}</button>`).join('')}</div>
    <div class="chips">${['전체',...SPORTS].map(s=>`<button class="chip${s===guideSport?' on':''}" data-gs="${s}">${s}</button>`).join('')}</div></div>`;
  }else{
    const opts=LAYERS.map(l=>`<optgroup label="${LAYNAME[l]}">${STRUCT.filter(s=>s.layer===l).map(s=>`<option value="${s.id}"${s.id===form.struct?' selected':''}>${esc(short(s.ko))}</option>`).join('')}</optgroup>`).join('');
    const mid=BY[form.struct]&&BY[form.struct].mid;
    lt.innerHTML=`<div class="form">
      <div style="font-size:12px;color:var(--mut)">새 부상 기록 — 3D 모델에서 부위를 직접 눌러도 선택됩니다.</div>
      <label>부위(구조물)<select id="f-struct">${opts}</select></label>
      <label>좌우<div class="seg" id="f-side">${(mid?['M']:['L','R','B']).map(s=>`<button data-side="${s}" class="${(mid?'M':form.side)===s?'on':''}">${s==='L'?'왼쪽':s==='R'?'오른쪽':s==='B'?'양쪽':'정중앙'}</button>`).join('')}</div></label>
      <div class="two"><label>손상 종류<select id="f-type">${TYPES.map(t=>`<option${t===form.type?' selected':''}>${t}</option>`).join('')}</select></label>
        <label>상태<select id="f-status">${Object.entries(STATUS).map(([k,v])=>`<option value="${k}"${k===form.status?' selected':''}>${v}</option>`).join('')}</select></label></div>
      <label>심각도<div class="seg" id="f-sev">${[1,2,3].map(n=>`<button data-sev="${n}" class="${form.severity===n?'on':''}">${['경미','중등','심함'][n-1]}</button>`).join('')}</div></label>
      <div class="two"><label>발생일<input type="date" id="f-date" value="${esc(form.date)}"></label>
        <label>원인 동작/상황<select id="f-cause"><option value="">선택 안 함</option>${POSES.map(p=>`<option value="${p.id}"${p.id===form.cause?' selected':''}>${esc(p.ko)}</option>`).join('')}<option value="_other"${form.cause==='_other'?' selected':''}>기타(스파링·시합 등)</option></select></label></div>
      <label>메모<textarea id="f-note" rows="2" placeholder="통증 양상, 진단 결과, 담당의 지시 등">${esc(form.note)}</textarea></label>
      <button class="btn" id="f-add">기록 추가</button>
    </div>`;
  }
}
function renderList(){
  const el=$('#list');let html='';
  if(tab==='real'){el.innerHTML='';return;}
  if(tab==='anat'){
    const qq=q.trim().toLowerCase();let n=0;
    for(const lay of LAYERS){
      const items=STRUCT.filter(s=>s.layer===lay&&(!qq||(s.ko+' '+s.en+' '+s.region+' '+s.id).toLowerCase().includes(qq)));
      if(!items.length)continue;n+=items.length;
      html+=`<div class="grp" style="--c:var(--${lay})"><i></i>${LAYNAME[lay]} · ${items.length}</div>`;
      html+=items.map(s=>`<button class="it${s.id===selId?' on':''}" data-st="${s.id}">${esc(short(s.ko))}<em>${esc(s.region)}</em></button>`).join('');
    }
    el.innerHTML=n?html:'<div class="empty">찾는 이름이 없습니다.</div>';
  }else if(tab==='pose'){
    const items=POSES.filter(p=>poseSport==='전체'||p.sports.includes(poseSport));
    html=items.map(p=>`<button class="it${p.id===poseId?' on':''}" data-po="${p.id}"><span>${esc(p.ko)}<span class="sub">${esc(p.sports.join(' · '))}</span></span></button>`).join('');
    html+=`<div style="padding:8px"><button class="btn sec2 sm" id="pose-reset">기본 자세(해부학 자세)로</button></div>`;
    el.innerHTML=html;
  }else if(tab==='guide'){
    const qq=q.trim().toLowerCase();
    const items=INJURIES.filter(i=>(guideCat==='전체'||i.cat===guideCat)&&(guideSport==='전체'||i.sports.includes(guideSport))&&(!qq||(i.ko+i.mech+i.signs+i.structs.map(s=>BY[s[0]].ko).join(' ')).toLowerCase().includes(qq)));
    html=items.map(i=>`<button class="it${i.id===guideId?' on':''}" data-gi="${i.id}"><span>${esc(i.ko)}<span class="sub">${esc(i.cat)} · ${esc(i.sports.slice(0,3).join(' · '))}</span></span></button>`).join('');
    el.innerHTML=html||'<div class="empty">조건에 맞는 항목이 없습니다.</div>';
  }else{
    const items=[...LOG].sort((a,b)=>(b.date||'').localeCompare(a.date||''));
    html=items.map(i=>{
      const sv=LVCOL[i.severity||2];
      return `<div class="log${i.id===logSel?' on':''}" data-lg="${i.id}">
        <div class="t"><span class="sev" style="background:${sv}"></span><b>${esc(injName(i))}</b><span class="st ${i.status}">${STATUS[i.status]||''}</span></div>
        <div class="m">${esc(i.type||'')} · ${esc(i.date||'')}${i.cause&&POSE_BY[i.cause]?' · '+esc(POSE_BY[i.cause].ko):i.cause==='_other'?' · 스파링/시합':''}</div>
        ${i.note?`<div class="m">${esc(i.note)}</div>`:''}
        <div class="row"><select data-ls="${i.id}" aria-label="상태 변경">${Object.entries(STATUS).map(([k,v])=>`<option value="${k}"${k===i.status?' selected':''}>${v}</option>`).join('')}</select>
        <button class="btn sec2 sm" data-ldel="${i.id}">${confirmDel===i.id?'정말 삭제':'삭제'}</button></div></div>`;
    }).join('');
    html+=`<div class="form io"><label>내보내기/가져오기 (JSON)<textarea id="io" spellcheck="false"></textarea></label>
      <div style="display:flex;gap:6px;flex-wrap:wrap"><button class="btn sec2 sm" id="io-exp">내보내기 표시</button><button class="btn sec2 sm" id="io-copy">복사</button><button class="btn sec2 sm" id="io-imp">붙여넣은 JSON 가져오기</button></div>
      <div id="io-msg" style="font-size:11.5px;color:var(--mut)">기록은 이 브라우저에만 저장됩니다. 다른 기기로 옮기려면 내보내기 JSON을 복사해 두세요.</div></div>`;
    el.innerHTML=items.length?html:`<div class="empty">아직 기록이 없습니다. 위 양식으로 첫 부상을 추가하세요.</div>`+html.slice(html.indexOf('<div class="form io">'));
  }
}
function markList(){
  document.querySelectorAll('#list .it').forEach(b=>{
    const on=(tab==='anat'&&b.dataset.st===selId)||(tab==='pose'&&b.dataset.po===poseId)||(tab==='guide'&&b.dataset.gi===guideId);
    b.classList.toggle('on',!!on);
  });
}

/* ---------- 오른쪽 패널 ---------- */
function conflicts(stress){
  const out=[];
  for(const [id,side,lv,why] of stress){
    for(const inj of activeLog()){
      if(inj.struct===id&&sideOK(inj.side,side))out.push({inj,id,side,lv,why});
    }
  }
  return out;
}
function poseCard(p){
  const cf=conflicts(p.stress);
  const rel=INJURIES.filter(i=>(i.poses||[]).includes(p.id));
  return `<div class="tagrow">${p.sports.map(s=>`<span class="tag">${esc(s)}</span>`).join('')}</div>
  <h2>${esc(p.ko)}</h2>
  ${cf.length?`<div class="warnbar">⚠ <b>내 부상 기록과 겹칩니다.</b><br>${cf.map(c=>`${esc(injName(c.inj))}(${STATUS[c.inj.status]}) — ${esc(c.why||'')}`).join('<br>')}<br>이 동작은 의료진·코치와 상의해 조절하세요.</div>`:''}
  <p class="desc">${esc(p.desc)}</p>
  <div class="note"><b>해부학 포인트</b>${esc(p.anat)}</div>
  <h4>부하가 걸리는 구조물 (눌러서 확인)</h4>
  <ul class="stl">${p.stress.slice().sort((a,b)=>b[2]-a[2]).map(([id,side,lv,why])=>`<li data-go-st="${id}" data-side="${side}"><span class="dot" style="background:${LVCOL[lv]}"></span><span><b>${esc((side==='L'?'왼 ':side==='R'?'오른 ':'')+short(BY[id].ko))}</b> <span class="why">· 부하 ${LVNAME[lv]} — ${esc(why)}</span></span></li>`).join('')}</ul>
  ${rel.length?`<h4>이 동작과 관련된 흔한 부상</h4><div class="rel">${rel.map(i=>`<button data-go-inj="${i.id}">${esc(i.ko)}</button>`).join('')}</div>`:''}
  <div class="note ok"><b>훈련·예방 포인트</b>${esc(p.train)}</div>`;
}
function injCard(i){
  const rp=POSES.filter(p=>(i.poses||[]).includes(p.id));
  return `<div class="tagrow"><span class="tag">${esc(i.cat)}</span>${i.sports.map(s=>`<span class="tag">${esc(s)}</span>`).join('')}</div>
  <h2>${esc(i.ko)}</h2>
  <h4>어떻게 생기나</h4><p class="desc" style="margin-top:0">${esc(i.mech)}</p>
  <h4>흔한 증상</h4><p class="desc" style="margin-top:0">${esc(i.signs)}</p>
  <div class="note red"><b>즉시 진료가 필요한 신호</b>${esc(i.red)}</div>
  <div class="note"><b>회복·복귀 (일반적 범위, 개인차 큼)</b>${esc(i.rec)}</div>
  <div class="note ok"><b>예방·훈련 포인트</b>${esc(i.prev)}</div>
  <h4>관련 구조물 (3D에서 강조됨)</h4>
  <ul class="stl">${i.structs.map(([id,side],k)=>`<li data-go-st="${id}" data-side="${side}"><span class="dot" style="background:${k===0?LVCOL[3]:LVCOL[2]}"></span><span><b>${esc((side==='L'?'왼 ':side==='R'?'오른 ':'')+short(BY[id].ko))}</b> <span class="why">· ${LAYNAME[BY[id].layer]}</span></span></li>`).join('')}</ul>
  ${rp.length?`<h4>관련 동작 (3D 자세로 보기)</h4><div class="rel">${rp.map(p=>`<button data-go-pose="${p.id}">${esc(p.ko)}</button>`).join('')}</div>`:''}
  <p style="margin:14px 0 0"><button class="btn" data-addlog="${i.id}">이 부상을 내 기록에 추가</button></p>`;
}
function structCard(id){
  const s=BY[id];
  const inj=INJURIES.filter(i=>i.structs.some(x=>x[0]===id));
  const pos=POSES.filter(p=>p.stress.some(x=>x[0]===id&&x[2]>=2));
  const myl=LOG.filter(i=>i.struct===id);
  const inPose=tab==='pose'&&poseId?POSE_BY[poseId].stress.filter(x=>x[0]===id):[];
  const rel=s.rel.filter(r=>BY[r]);
  return `<div style="margin-top:${tab==='pose'&&poseId||tab==='guide'&&guideId?'22px':'0'};${tab==='pose'&&poseId||tab==='guide'&&guideId?'border-top:1px solid var(--line);padding-top:14px':''}">
  <span class="badge ${s.layer}">${LAYNAME[s.layer]}</span>
  <h2>${esc(s.ko)}</h2><div class="en">${esc(s.en)}</div><div class="reg">부위 · ${esc(s.region)}${selSide&&!s.mid?' · 선택: '+(selSide==='L'?'왼쪽':'오른쪽'):''}</div>
  ${inPose.length?`<div class="warnbar" style="background:#2a2113;border-color:#7a6320;color:#ffe6a8">이 동작에서: ${inPose.map(x=>`부하 ${LVNAME[x[2]]} — ${esc(x[3])}`).join(' / ')}</div>`:''}
  ${myl.length?`<div class="warnbar">⚠ 내 기록: ${myl.map(i=>`${esc(injName(i))} (${STATUS[i.status]}, ${esc(i.date)})`).join(' / ')}</div>`:''}
  <p class="desc">${esc(s.desc)}</p>
  ${s.note?`<div class="note" style="--c:var(--${s.layer})"><b>알아두기</b>${esc(s.note)}</div>`:''}
  ${inj.length?`<h4>격투기에서 관련된 부상</h4><div class="rel">${inj.map(i=>`<button data-go-inj="${i.id}">${esc(i.ko)}</button>`).join('')}</div>`:''}
  ${pos.length?`<h4>이 구조물에 부하가 큰 동작</h4><div class="rel">${pos.map(p=>`<button data-go-pose="${p.id}">${esc(p.ko)}</button>`).join('')}</div>`:''}
  ${rel.length?`<h4>함께 보기</h4><div class="rel">${rel.map(r=>`<button data-go-st="${r}">${esc(short(BY[r].ko))}</button>`).join('')}</div>`:''}
  </div>`;
}
function logSummary(){
  const act=activeLog();
  if(!LOG.length)return `<div class="hint"><h2 style="margin-top:0">내 부상 기록</h2><p>선수의 부상을 구조물 단위로 기록하면 3D 모델에 <b style="color:var(--l2)">빛나는 표시</b>로 남고, 동작 탭에서 그 부위에 부하가 큰 동작에 경고가 뜹니다.</p>
  <ul><li>단계(급성기 → 회복기 → 복귀 훈련 → 완치)를 바꿔 가며 추적</li><li>동작 탭에서 ‘내 부상과 겹침’ 경고 확인</li><li>JSON으로 내보내 백업·공유</li></ul></div>`;
  const risky=new Map();
  act.forEach(inj=>POSES.forEach(p=>p.stress.forEach(([id,side,lv])=>{if(id===inj.struct&&sideOK(inj.side,side)&&lv>=2){const e=risky.get(p.id)||{p,names:new Set()};e.names.add(injName(inj));risky.set(p.id,e);}})));
  return `<h2 style="margin-top:0">내 부상 요약</h2>
  <p class="desc">전체 ${LOG.length}건 · 진행 중 ${act.length}건 · 완치 ${LOG.length-act.length}건</p>
  ${Object.keys(STATUS).filter(k=>k!=='healed'&&act.some(i=>i.status===k)).map(k=>`<div class="note" style="--c:var(--${k==='acute'?'l3':k==='recovering'?'l1':'acc'})"><b>${STATUS[k]} (${act.filter(i=>i.status===k).map(injName).map(esc).join(', ')})</b>${esc(STAGE_TXT[k])}</div>`).join('')}
  ${risky.size?`<h4>조심해야 할 동작 (부하 ‘중간’ 이상)</h4><ul class="stl">${[...risky.values()].map(e=>`<li data-go-pose="${e.p.id}"><span class="dot" style="background:var(--l2)"></span><span><b>${esc(e.p.ko)}</b> <span class="why">· ${[...e.names].map(esc).join(', ')}</span></span></li>`).join('')}</ul>`:'<p class="desc">진행 중인 부상과 겹치는 고부하 동작이 없습니다.</p>'}
  <p class="desc" style="font-size:12px;color:var(--mut)">복귀 단계와 허용 동작은 반드시 담당 의료진·코치와 함께 정하세요. 이 목록은 앱에 입력된 일반 정보에 따른 참고용입니다.</p>`;
}
function realCard(){
  return `<h2 style="margin-top:0">인간의 골격 (실사 3D 스캔)</h2>
  <p class="desc">실제 골격을 스캔한 고해상도 모델로, 자체 모델보다 뼈의 굴곡·돌기·관절면이 정확합니다. 뼈 이름과 위치를 눈으로 익히는 용도로 보세요.</p>
  <div class="note"><b>출처·저작권</b><a href="https://sketchfab.com/models/337822a2d4bb43358c653dcf425e28ec" target="_blank" rel="noopener" style="color:#8fb8ff">인간의 골격 3D model</a> by <a href="https://www.artec3d.com/" target="_blank" rel="noopener" style="color:#8fb8ff">Artec 3D</a> (<a href="https://www.artec3d.com/ko/3d-models/human-skeleton-hd" target="_blank" rel="noopener" style="color:#8fb8ff">모델 페이지</a>). 모델의 저작권과 이용 조건은 원 제작자에게 있으며, 이 앱은 Sketchfab 공식 임베드로 표시만 합니다.</div>
  <div class="hint" style="margin-top:12px">부상 위치·인대·신경·동작 자세는 ①~④ 탭에서 확인하세요.</div>`;
}
function intro(){
  return `<div class="hint"><h2 style="margin-top:0">구조물을 선택해 보세요</h2>
  <p>3D 모델을 <b>드래그로 회전</b>, 휠/핀치로 확대, Shift+드래그(또는 우클릭 드래그)로 이동합니다. 위쪽 버튼으로 앞·뒤·옆 모습으로 바로 전환하고, 아래 <b>근육</b> 체크로 근육층을 켜고 끕니다.</p>
  <ul><li><b>해부 탐색</b> — 뼈·인대·신경·근육을 눌러 이름·기능·관련 부상을 확인</li><li><b>동작별 자세</b> — 잽·킥·테이크다운·관절기 자세를 취하고 부하 부위 확인</li><li><b>부상 사전</b> — 격투기 빈발 부상의 원인·증상·응급 신호</li><li><b>내 부상 기록</b> — 부위별 부상 추적과 위험 동작 경고</li></ul></div>`;
}
function renderRight(){
  let h='';
  if(tab==='pose'&&poseId)h+=poseCard(POSE_BY[poseId]);
  else if(tab==='guide'&&guideId)h+=injCard(INJ_BY[guideId]);
  else if(tab==='log')h+=logSummary();
  else if(tab==='real')h+=realCard();
  if(selId)h+=structCard(selId);
  if(!h)h=intro();
  $('#right').innerHTML=h+DISC;
}
function renderPosebar(){
  const b=$('#posebar');
  if(!poseId){b.style.display='none';return;}
  const p=POSE_BY[poseId];
  b.style.display='flex';
  b.innerHTML=`<b>${esc(p.ko)}</b>${tab==='pose'?`<span class="lv"><i style="background:var(--l1)"></i>낮음</span><span class="lv"><i style="background:var(--l2)"></i>중간</span><span class="lv"><i style="background:var(--l3)"></i>높음</span>`:''}<button class="chip" id="pb-reset">기본 자세로</button>`;
}

/* ---------- 기록 CRUD ---------- */
function addLog(entry){
  LOG.push(Object.assign({id:'i'+Date.now().toString(36)+Math.random().toString(36).slice(2,6),created:today()},entry));
  saveLog();syncMarkers();
}
function structDefaultSide(id){return BY[id]&&BY[id].mid?'M':'L';}

/* ---------- 이벤트 ---------- */
document.addEventListener('click',e=>{
  const t=e.target;let b;
  if((b=t.closest('.tab')))return setTab(b.dataset.tab);
  if((b=t.closest('[data-v]')))return E3.view(b.dataset.v);
  if(t.closest('#zin'))return E3.zoom(.75);
  if(t.closest('#zout'))return E3.zoom(1.33);
  if(t.closest('#zfit'))return E3.reset();
  if((b=t.closest('[data-st]'))&&b.closest('#list'))return selectStruct(b.dataset.st,{focus:true});
  if((b=t.closest('[data-po]')))return selectPose(b.dataset.po);
  if((b=t.closest('[data-gi]')))return selectGuide(b.dataset.gi);
  if((b=t.closest('[data-ps]'))){poseSport=b.dataset.ps;renderLeftTop();return renderList();}
  if((b=t.closest('[data-gc]'))){guideCat=b.dataset.gc;renderLeftTop();return renderList();}
  if((b=t.closest('[data-gs]'))){guideSport=b.dataset.gs;renderLeftTop();return renderList();}
  if(t.closest('#pose-reset')||t.closest('#pb-reset'))return selectPose(null);
  if((b=t.closest('[data-go-st]'))){const id=b.dataset.goSt,sd=b.dataset.side;selectStruct(id,{focus:true,side:sd&&sd!=='B'?sd:null});return;}
  if((b=t.closest('[data-go-inj]'))){if(tab!=='guide')setTab('guide');selId=null;selectGuide(b.dataset.goInj);return;}
  if((b=t.closest('[data-go-pose]'))){if(tab!=='pose')setTab('pose');selectPose(b.dataset.goPose);return;}
  if((b=t.closest('[data-addlog]'))){
    const inj=INJ_BY[b.dataset.addlog],first=inj.structs[0];
    Object.assign(form,{struct:first[0],side:first[1]==='B'||first[1]==='M'?structDefaultSide(first[0]):first[1],type:TYPES[0],note:'',cause:(inj.poses||[])[0]||'',date:today(),status:'acute'});
    setTab('log');return;
  }
  // 로그 탭
  if((b=t.closest('[data-side]'))&&b.closest('#f-side')){form.side=b.dataset.side;return renderLeftTop();}
  if((b=t.closest('[data-sev]'))){form.severity=+b.dataset.sev;return renderLeftTop();}
  if(t.closest('#f-add')){
    if(!BY[form.struct])return;
    const side=BY[form.struct].mid?'M':form.side;
    addLog({struct:form.struct,side,type:form.type,severity:form.severity,date:form.date||today(),status:form.status,cause:form.cause,note:form.note.trim()});
    form.note='';renderLeftTop();renderList();renderRight();
    E3.focus(form.struct,side==='B'||side==='M'?undefined:side);
    return;
  }
  if((b=t.closest('[data-ldel]'))){
    const id=b.dataset.ldel;
    if(confirmDel===id){LOG=LOG.filter(i=>i.id!==id);saveLog();syncMarkers();confirmDel=null;renderList();renderRight();}
    else{confirmDel=id;renderList();}
    return;
  }
  if(t.closest('select'))return;
  if((b=t.closest('[data-lg]'))){
    const i=LOG.find(x=>x.id===b.dataset.lg);if(!i)return;
    logSel=i.id;selId=i.struct;selSide=i.side;E3.select(i.struct);E3.focus(i.struct,i.side==='B'||i.side==='M'?undefined:i.side);renderList();renderRight();return;
  }
  if(t.closest('#io-exp')){$('#io').value=JSON.stringify(LOG,null,1);$('#io-msg').textContent=`${LOG.length}건 표시됨`;return;}
  if(t.closest('#io-copy')){
    const ta=$('#io');ta.value=JSON.stringify(LOG,null,1);
    const done=ok=>$('#io-msg').textContent=ok?'복사했습니다.':'복사가 막혀 있어 위 텍스트를 직접 선택해 복사하세요.';
    try{navigator.clipboard.writeText(ta.value).then(()=>done(true),()=>{ta.select();done(false);});}catch(_){ta.select();done(false);}
    return;
  }
  if(t.closest('#io-imp')){
    try{
      const arr=JSON.parse($('#io').value);if(!Array.isArray(arr))throw 0;
      let n=0;
      for(const r of arr){
        if(!r||!BY[r.struct])continue;
        if(LOG.some(x=>x.id===r.id))continue;
        LOG.push({id:String(r.id||'i'+Date.now().toString(36)+Math.random().toString(36).slice(2,6)),struct:r.struct,side:['L','R','B','M'].includes(r.side)?r.side:'B',type:String(r.type||''),severity:[1,2,3].includes(r.severity)?r.severity:2,date:String(r.date||''),status:STATUS[r.status]?r.status:'acute',cause:String(r.cause||''),note:String(r.note||''),created:String(r.created||today())});n++;
      }
      saveLog();syncMarkers();renderList();renderRight();$('#io-msg').textContent=`${n}건 가져왔습니다.`;
    }catch(_){$('#io-msg').textContent='JSON 형식을 읽을 수 없습니다. 내보낸 형식 그대로 붙여넣어 주세요.';}
    return;
  }
});
document.addEventListener('input',e=>{
  const t=e.target;
  if(t.id==='q'){q=t.value;renderList();}
  else if(t.id==='bop')E3.setBoneOpacity(t.value/100);
  else if(t.id==='mop')E3.setMuscleOpacity(t.value/100);
  else if(t.id==='sop')E3.setSkinOpacity(t.value/100);
  else if(t.id==='f-note')form.note=t.value;
});
document.addEventListener('change',e=>{
  const t=e.target;
  if(t.id==='f-struct'){form.struct=t.value;form.side=structDefaultSide(t.value)==='M'?'M':(form.side==='M'?'L':form.side);renderLeftTop();E3.select(form.struct);selId=form.struct;renderRight();E3.focus(form.struct);}
  else if(t.id==='f-type')form.type=t.value;
  else if(t.id==='f-status')form.status=t.value;
  else if(t.id==='f-date')form.date=t.value;
  else if(t.id==='f-cause')form.cause=t.value;
  else if(t.dataset&&t.dataset.ls){const i=LOG.find(x=>x.id===t.dataset.ls);if(i){i.status=t.value;saveLog();syncMarkers();renderList();renderRight();}}
  else if(t.id==='t-bone')E3.setLayer('bone',t.checked);
  else if(t.id==='t-lig')E3.setLayer('lig',t.checked);
  else if(t.id==='t-nerve')E3.setLayer('nerve',t.checked);
  else if(t.id==='t-muscle')E3.setLayer('muscle',t.checked);
  else if(t.id==='t-skin')E3.setSkin(t.checked);
});
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&(e.target.tagName!=='INPUT')){selectStruct(null);}});
function fromHash(){
  const h=location.hash.slice(1);if(!h)return;
  if(h.startsWith('pose-')&&POSE_BY[h.slice(5)]){setTab('pose');selectPose(h.slice(5));}
  else if(h.startsWith('inj-')&&INJ_BY[h.slice(4)]){setTab('guide');selectGuide(h.slice(4));}
  else if(BY[h]){selectStruct(h,{focus:true});}
}
window.addEventListener('hashchange',()=>{const h=location.hash.slice(1);if(h&&h!==selId)fromHash();});

renderLeftTop();renderList();renderRight();syncMarkers();
fromHash();
window.__app={setTab,selectPose,selectGuide,selectStruct,get LOG(){return LOG;},addLog};
})();
