/* 3D 엔진: 2D 구조물 정의(data.js) + 메타(meta3d.js) → three.js 장면, 리깅, 자세, 선택/강조 */
"use strict";
const E3=(function(){
const S=0.01;
const LIMB=['upperarm','forearm','hand','thigh','shin','foot'];
let renderer,scene,camera,canvas,modelRoot,floorMesh,skinMeshes=[],markerGroup;
const rig={},REST={},BI={},Ks=[],boneNames=[];
const struct3={},pickables=[],softs=[];
const state={sel:null,stress:null,layers:{bone:true,lig:true,nerve:true,muscle:false},boneOp:1,muscleOp:.9,skin:true,skinOp:.22,skinSolid:false,injuries:[]};
const LAYER_COL={bone:0xd6cbae,lig:0x4cc9f0,nerve:0xffd84a,muscle:0xb8453d};
const SEL_COL=0xff4f8b, STRESS_COL={1:0xffc83d,2:0xff8a1f,3:0xff2d2d};
const V3=THREE.Vector3;

/* ---------- 뼈대 ---------- */
const BD=[['hips',null,[0,40,-8]],['spine','hips',[0,110,-6]],['chest','spine',[0,200,-30]],['neck','chest',[0,307,-12]],['head','neck',[0,360,-8]]];
for(const [s,sx] of [['L',1],['R',-1]]){
  BD.push(['upperarm'+s,'chest',[sx*84,276,-4]],['forearm'+s,'upperarm'+s,[sx*105,114,-3]],['hand'+s,'forearm'+s,[sx*116,-20,-3]],
          ['finger'+s,'hand'+s,[sx*115,-73,-3]],['tip'+s,'finger'+s,[sx*115,-93,-3]],['thumb'+s,'hand'+s,[sx*136,-63,-3]],
          ['thigh'+s,'hips',[sx*38,30,0]],['shin'+s,'thigh'+s,[sx*27,-206,0]],['foot'+s,'shin'+s,[sx*28,-376,-2]]);
}
const boneFor=(base,side)=>LIMB.includes(base)?base+(side==='R'?'R':'L'):base;

function makeRig(){
  modelRoot=new THREE.Group();modelRoot.scale.setScalar(S);scene.add(modelRoot);
  BD.forEach(([n,p,pv],i)=>{
    const o=new THREE.Group();REST[n]=new V3(...pv);BI[n]=i;boneNames.push(n);
    if(p){o.position.copy(REST[n]).sub(REST[p]);rig[p].add(o);}else{o.position.copy(REST[n]);modelRoot.add(o);}
    o.rotation.order='XZY';rig[n]=o;Ks.push(new THREE.Matrix4());
  });
}

/* ---------- 기하 도우미 ---------- */
function mergeGeos(list){
  const pos=[],nor=[],idx=[];let off=0;
  for(const g of list){
    const gg=g.index?g:g;
    const p=g.attributes.position.array,n=g.attributes.normal?g.attributes.normal.array:null;
    for(let i=0;i<p.length;i++){pos.push(p[i]);nor.push(n?n[i]:0);}
    if(g.index){const ix=g.index.array;for(let i=0;i<ix.length;i++)idx.push(ix[i]+off);}
    else{for(let i=0;i<p.length/3;i++)idx.push(i+off);}
    off+=p.length/3;
  }
  const out=new THREE.BufferGeometry();
  out.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));
  out.setAttribute('normal',new THREE.Float32BufferAttribute(nor,3));
  out.setIndex(idx);return out;
}
const UP=new V3(0,1,0);
function capsuleGeo(a,b,r,seg=8){
  const d=new V3().subVectors(b,a),L=d.length();if(L<1e-4)return new THREE.SphereGeometry(r,seg,6).translate(a.x,a.y,a.z);
  const q=new THREE.Quaternion().setFromUnitVectors(UP,d.clone().normalize());
  const m=new THREE.Matrix4().compose(new V3().addVectors(a,b).multiplyScalar(.5),q,new V3(1,1,1));
  const cyl=new THREE.CylinderGeometry(r,r,L,seg,1,true).applyMatrix4(m);
  const s1=new THREE.SphereGeometry(r,seg,6).translate(a.x,a.y,a.z),s2=new THREE.SphereGeometry(r,seg,6).translate(b.x,b.y,b.z);
  return mergeGeos([cyl,s1,s2]);
}
function ellGeo(c,r,rotZ=0,seg=14){
  const g=new THREE.SphereGeometry(1,seg,Math.max(8,seg*.7|0));
  g.applyMatrix4(new THREE.Matrix4().compose(new V3(...c),new THREE.Quaternion().setFromEuler(new THREE.Euler(0,0,rotZ)),new V3(...r)));
  return g;
}
function tubeGeo(points,radius,radial=6,caps=false){
  const n=points.length;if(n<2)return null;
  const pos=[],nor=[],idx=[];let prevN=null;
  for(let i=0;i<n;i++){
    const a=points[Math.max(0,i-1)],b=points[Math.min(n-1,i+1)];
    const T=new V3().subVectors(b,a).normalize();
    let N;
    if(!prevN){N=Math.abs(T.y)<.9?new V3(0,1,0).cross(T).normalize():new V3(1,0,0).cross(T).normalize();}
    else{N=prevN.clone().sub(T.clone().multiplyScalar(prevN.dot(T))).normalize();}
    prevN=N;const B=new V3().crossVectors(T,N);
    const r=typeof radius==='function'?radius(i/(n-1)):radius;
    for(let j=0;j<radial;j++){
      const an=j/radial*Math.PI*2,c=Math.cos(an),s=Math.sin(an);
      const dx=N.x*c+B.x*s,dy=N.y*c+B.y*s,dz=N.z*c+B.z*s;
      pos.push(points[i].x+dx*r,points[i].y+dy*r,points[i].z+dz*r);nor.push(dx,dy,dz);
    }
  }
  for(let i=0;i<n-1;i++)for(let j=0;j<radial;j++){
    const a=i*radial+j,b=i*radial+(j+1)%radial,c=(i+1)*radial+j,d=(i+1)*radial+(j+1)%radial;
    idx.push(a,b,c,b,d,c);
  }
  let g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setAttribute('normal',new THREE.Float32BufferAttribute(nor,3));g.setIndex(idx);
  if(caps){const r=typeof radius==='function'?radius(0):radius;g=mergeGeos([g,new THREE.SphereGeometry(r,8,6).translate(points[0].x,points[0].y,points[0].z),new THREE.SphereGeometry(r,8,6).translate(points[n-1].x,points[n-1].y,points[n-1].z)]);}
  return g;
}
function dashPieces(points,dash=6,gap=4){
  const cum=[0];for(let i=1;i<points.length;i++)cum.push(cum[i-1]+points[i].distanceTo(points[i-1]));
  const total=cum[cum.length-1],pieces=[];
  const at=d=>{let i=1;while(i<cum.length-1&&cum[i]<d)i++;const t=(d-cum[i-1])/Math.max(1e-6,cum[i]-cum[i-1]);return points[i-1].clone().lerp(points[i],t);};
  for(let s=0;s<total;s+=dash+gap){
    const e=Math.min(total,s+dash),pc=[at(s)];
    for(let i=0;i<cum.length;i++)if(cum[i]>s&&cum[i]<e)pc.push(points[i]);
    pc.push(at(e));if(pc.length>=2)pieces.push(pc);
  }
  return pieces;
}

// 비색인(non-indexed) 지오메트리에서 같은 위치의 정점 법선을, 각도 차가 작은 면끼리만 평균내어 부드럽게 만든다
function smoothNormals(g,deg){
  const pos=g.attributes.position.array,n=pos.length/9,nor=new Float32Array(pos.length),fn=new Float32Array(n*3);
  const key=(x,y,z)=>Math.round(x*20)+','+Math.round(y*20)+','+Math.round(z*20),map=new Map();
  for(let f=0;f<n;f++){
    const o=f*9,ax=pos[o+3]-pos[o],ay=pos[o+4]-pos[o+1],az=pos[o+5]-pos[o+2],bx=pos[o+6]-pos[o],by=pos[o+7]-pos[o+1],bz=pos[o+8]-pos[o+2];
    let x=ay*bz-az*by,y=az*bx-ax*bz,z=ax*by-ay*bx;const l=Math.hypot(x,y,z)||1;fn[f*3]=x/l;fn[f*3+1]=y/l;fn[f*3+2]=z/l;
    for(let v=0;v<3;v++){const k=key(pos[o+v*3],pos[o+v*3+1],pos[o+v*3+2]);let a=map.get(k);if(!a)map.set(k,a=[]);a.push(f);}
  }
  const th=Math.cos(deg*Math.PI/180);
  for(let f=0;f<n;f++)for(let v=0;v<3;v++){
    const o=f*9+v*3,list=map.get(key(pos[o],pos[o+1],pos[o+2]));let x=0,y=0,z=0;
    for(const q of list){const d=fn[q*3]*fn[f*3]+fn[q*3+1]*fn[f*3+1]+fn[q*3+2]*fn[f*3+2];if(d>=th){x+=fn[q*3];y+=fn[q*3+1];z+=fn[q*3+2];}}
    const l=Math.hypot(x,y,z)||1;nor[o]=x/l;nor[o+1]=y/l;nor[o+2]=z/l;
  }
  g.setAttribute('normal',new THREE.BufferAttribute(nor,3));
}

/* ---------- SVG 경로/변환 ---------- */
function parsePath(d){
  const tk=d.match(/[MLCQZ]|-?\d*\.?\d+(?:e-?\d+)?/gi),subs=[];let cur=null,i=0,cx=0,cy=0,cmd='';
  const num=()=>parseFloat(tk[i++]);
  while(i<tk.length){
    if(/[A-Za-z]/.test(tk[i]))cmd=tk[i++];
    if(cmd==='M'){cx=num();cy=num();cur=[[cx,cy]];subs.push(cur);cmd='L';}
    else if(cmd==='L'){cx=num();cy=num();cur.push([cx,cy]);}
    else if(cmd==='C'){const x1=num(),y1=num(),x2=num(),y2=num(),x=num(),y=num();
      for(let s=1;s<=10;s++){const t=s/10,u=1-t;cur.push([u*u*u*cx+3*u*u*t*x1+3*u*t*t*x2+t*t*t*x,u*u*u*cy+3*u*u*t*y1+3*u*t*t*y2+t*t*t*y]);}cx=x;cy=y;}
    else if(cmd==='Q'){const x1=num(),y1=num(),x=num(),y=num();
      for(let s=1;s<=8;s++){const t=s/8,u=1-t;cur.push([u*u*cx+2*u*t*x1+t*t*x,u*u*cy+2*u*t*y1+t*t*y]);}cx=x;cy=y;}
    else if(cmd==='Z'){cmd='';}
    else i++;
  }
  return subs;
}
function densify(poly,maxStep=9){
  const out=[poly[0]];
  for(let i=1;i<poly.length;i++){
    const a=poly[i-1],b=poly[i],L=Math.hypot(b[0]-a[0],b[1]-a[1]),n=Math.max(1,Math.ceil(L/maxStep));
    for(let s=1;s<=n;s++)out.push([a[0]+(b[0]-a[0])*s/n,a[1]+(b[1]-a[1])*s/n]);
  }
  return out;
}
function parseTF(tf){
  let m=[1,0,0,1,0,0];if(!tf)return {m,sc:1};
  const mul=(A,B)=>[A[0]*B[0]+A[2]*B[1],A[1]*B[0]+A[3]*B[1],A[0]*B[2]+A[2]*B[3],A[1]*B[2]+A[3]*B[3],A[0]*B[4]+A[2]*B[5]+A[4],A[1]*B[4]+A[3]*B[5]+A[5]];
  const re=/(translate|rotate|scale)\(([^)]*)\)/g;let r;
  while((r=re.exec(tf))){
    const a=r[2].trim().split(/[\s,]+/).map(parseFloat);let T;
    if(r[1]==='translate')T=[1,0,0,1,a[0],a[1]||0];
    else if(r[1]==='scale')T=[a[0],0,0,a[1]??a[0],0,0];
    else{const c=Math.cos(a[0]*Math.PI/180),s=Math.sin(a[0]*Math.PI/180);T=[c,s,-s,c,0,0];}
    m=mul(m,T);
  }
  return {m,sc:Math.sqrt(Math.abs(m[0]*m[3]-m[1]*m[2]))};
}
const applyTF=(t,x,y)=>[t.m[0]*x+t.m[2]*y+t.m[4],t.m[1]*x+t.m[3]*y+t.m[5]];

/* ---------- 스키닝 가중치 ---------- */
function trunkW(y){
  const a=sstep(108,128,y),b=sstep(146,166,y),c=sstep(262,288,y),d=sstep(380,410,y);
  return {head:1-a,neck:a-b,chest:b-c,spine:c-d,hips:d};
}
function weightsFor(spec,X,Y,side){
  const y=470-Y,dx=Math.abs(X),w={};
  const add=(n,v)=>{if(v>1e-3)w[n]=(w[n]||0)+v;};
  const addTrunk=k=>{const t=trunkW(y);for(const n in t)add(n,t[n]*k);};
  const sd=side==='R'?'R':'L';
  if(spec==='trunk'){addTrunk(1);}
  else if(spec==='arm'){
    const a=sstep(68,86,dx)*sstep(150,175,y);addTrunk(1-a);
    const e=sstep(344,372,y),h=sstep(478,502,y);
    add('upperarm'+sd,a*(1-e));add('forearm'+sd,a*(e-h));add('hand'+sd,a*h);
  }else if(spec==='arm2'){
    const a=sstep(158,200,y);addTrunk(1-a);
    const e=sstep(344,372,y),h=sstep(478,502,y);
    add('upperarm'+sd,a*(1-e));add('forearm'+sd,a*(e-h));add('hand'+sd,a*h);
  }else if(spec.startsWith('leg')){
    const [,r0,r1]=spec.split(':').map(Number);const l=sstep(r0,r1,y);addTrunk(1-l);
    const k=sstep(662,690,y),f=sstep(832,858,y);
    add('thigh'+sd,l*(1-k));add('shin'+sd,l*(k-f));add('foot'+sd,l*f);
  }else if(spec==='hand'){
    // 손바닥(hand) · 네 손가락 2분절(finger, tip) · 엄지(thumb) — 주먹 쥐기용
    // 엄지 중심선(MCP~끝)까지의 거리로 엄지에 속하는 정도를 정한다
    const ax=134,ay=528,bx=146,by=563,vx=bx-ax,vy=by-ay,u=Math.min(1,Math.max(0,((dx-ax)*vx+(y-ay)*vy)/(vx*vx+vy*vy)));
    const dd=Math.hypot(dx-(ax+vx*u),y-(ay+vy*u)),thm=1-sstep(6,7.6,dd);
    const f=sstep(540,548,y),t=sstep(560,568,y),th=thm*sstep(527,539,y),fm=(1-thm)*f;
    add('hand'+sd,1-th-fm);add('finger'+sd,fm*(1-t));add('tip'+sd,fm*t);add('thumb'+sd,th);
  }else if(spec.startsWith('head')){add('head',1);}
  const ent=Object.entries(w).sort((a,b)=>b[1]-a[1]).slice(0,3);
  const tot=ent.reduce((s,e)=>s+e[1],0)||1;
  const idx=[0,0,0],ww=[0,0,0];ent.forEach(([n,v],i)=>{idx[i]=BI[n];ww[i]=v/tot;});
  return {idx,ww};
}
function makeSoft(geo,spec,side,mat,meta){
  const pos=geo.attributes.position.array,n=pos.length/3;
  const si=new Uint8Array(n*3),sw=new Float32Array(n*3);
  for(let i=0;i<n;i++){const r=weightsFor(spec,pos[i*3],pos[i*3+1],side);for(let j=0;j<3;j++){si[i*3+j]=r.idx[j];sw[i*3+j]=r.ww[j];}}
  geo.attributes.position.setUsage(THREE.DynamicDrawUsage);
  const mesh=new THREE.Mesh(geo,mat);mesh.frustumCulled=false;Object.assign(mesh.userData,meta);
  softs.push({mesh,rest:Float32Array.from(pos),si,sw,normals:!!(meta.skin||meta.norm)});
  scene.add(mesh);return mesh;
}
function skinUpdate(){
  modelRoot.updateMatrixWorld(true);
  const T=new THREE.Matrix4();
  boneNames.forEach((n,i)=>{T.makeTranslation(-REST[n].x,-REST[n].y,-REST[n].z);Ks[i].multiplyMatrices(rig[n].matrixWorld,T);});
  const K=Ks.map(m=>m.elements);
  for(const s of softs){
    const p=s.mesh.geometry.attributes.position.array,r=s.rest,n=p.length/3;
    for(let i=0;i<n;i++){
      const x=r[i*3],y=r[i*3+1],z=r[i*3+2];let px=0,py=0,pz=0;
      for(let j=0;j<3;j++){const w=s.sw[i*3+j];if(w===0)continue;const m=K[s.si[i*3+j]];
        px+=w*(m[0]*x+m[4]*y+m[8]*z+m[12]);py+=w*(m[1]*x+m[5]*y+m[9]*z+m[13]);pz+=w*(m[2]*x+m[6]*y+m[10]*z+m[14]);}
      p[i*3]=px;p[i*3+1]=py;p[i*3+2]=pz;
    }
    s.mesh.geometry.attributes.position.needsUpdate=true;
    if(s.normals)s.mesh.geometry.computeVertexNormals();
    s.mesh.geometry.boundingBox=null;s.mesh.geometry.boundingSphere=null;
  }
}

/* ---------- 근육 가닥(strip) → 메쉬: 중심선을 따라 타원 단면을 loft ---------- */
function stripGeo(nodes,hint,sg,R=14){
  const n=nodes.length,sub=[];
  for(let i=0;i<n-1;i++){
    const p0=nodes[Math.max(0,i-1)],p1=nodes[i],p2=nodes[i+1],p3=nodes[Math.min(n-1,i+2)];
    const L=Math.hypot(p2[0]-p1[0],p2[1]-p1[1],p2[2]-p1[2]),m=Math.max(1,Math.round(L/6));
    for(let s=0;s<m;s++){const t=s/m,r=[0,1,2,3,4].map(k=>crs(p0[k],p1[k],p2[k],p3[k],t));
      r.push(p1[5]*(1-t)+p2[5]*t);sub.push(r);}
  }
  const last=nodes[n-1];sub.push([last[0],last[1],last[2],last[3],last[4],last[5]||0]);
  nodes.forEach(q=>{if(q[5]===undefined)q[5]=0;});
  const H=new V3(hint[0]*sg,hint[1],hint[2]),pos=[],ex=2/2.5,tend=[];
  const m=sub.length,P=sub.map(r=>new V3(r[0]*sg,r[1],r[2]));
  for(let i=0;i<m;i++){
    const T=new V3().subVectors(P[Math.min(m-1,i+1)],P[Math.max(0,i-1)]).normalize();
    let O=H.clone().sub(T.clone().multiplyScalar(H.dot(T)));
    if(O.length()<.15)O=Math.abs(T.y)<.9?new V3(0,1,0).cross(T):new V3(1,0,0).cross(T);
    O.normalize();const W=new V3().crossVectors(T,O).normalize();
    const a=Math.max(.35,sub[i][3]),b=Math.max(.35,sub[i][4]);
    for(let j=0;j<R;j++){const an=j/R*Math.PI*2,c=spw(Math.cos(an),ex)*a,sn=spw(Math.sin(an),ex)*b;
      pos.push(P[i].x+W.x*c+O.x*sn,P[i].y+W.y*c+O.y*sn,P[i].z+W.z*c+O.z*sn);}
    tend.push(sub[i][5]>.5);
  }
  // 각 고리 사이 면을 힘줄/근복으로 나눈다
  const cap0=m*R,cap1=m*R+1;
  let cx=[0,0,0],cy=[0,0,0];
  for(const [ri,k] of [[0,0],[m-1,1]]){let a=0,b=0,c=0;for(let j=0;j<R;j++){const q=(ri*R+j)*3;a+=pos[q];b+=pos[q+1];c+=pos[q+2];}pos.push(a/R,b/R,c/R);}
  const ib=[],it=[];
  const put=(isT,a,b,c)=>(isT?it:ib).push(a,b,c);
  for(let i=0;i<m-1;i++){const tt=tend[i]&&tend[i+1];
    for(let j=0;j<R;j++){const a=i*R+j,b=i*R+(j+1)%R,c=(i+1)*R+j,d=(i+1)*R+(j+1)%R;put(tt,a,b,c);put(tt,b,d,c);}}
  for(let j=0;j<R;j++){const b=(j+1)%R;put(tend[0],b,j,cap0);put(tend[m-1],(m-1)*R+j,(m-1)*R+b,cap1);}
  const mk=idx=>{if(!idx.length)return null;const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos.slice(),3));g.setIndex(idx);g.computeVertexNormals();return g;};
  return {belly:mk(ib),tendon:mk(it)};
}

/* ---------- 구조물 → 3D ---------- */
const mats={};
function matFor(layer,dark){
  if(layer==='muscle')return new THREE.MeshStandardMaterial({color:dark?0xe4d8bb:LAYER_COL.muscle,roughness:dark?.5:.62,metalness:0,side:THREE.DoubleSide});
  if(dark)return new THREE.MeshStandardMaterial({color:0x151b24,roughness:.9});
  if(layer==='bone')return new THREE.MeshStandardMaterial({color:LAYER_COL.bone,roughness:.62,metalness:.04,side:THREE.DoubleSide});
  return new THREE.MeshBasicMaterial({color:LAYER_COL[layer],side:THREE.DoubleSide});
}
const hitMat=new THREE.MeshBasicMaterial({visible:false});

function buildStruct(def){
  const sides=def.mid?['M']:['L','R'];
  const st={def,sides:{}};struct3[def.id]=st;
  const zf=Z[def.id]||(()=>0);
  const mapper=MAP[def.id]||((x,y,t,k)=>[x-200,470-y,zf(x,y,t,k)]);
  const foot=FOOT.has(def.id);
  const layer=def.layer,soft=!BONE[def.id];
  for(const side of sides){
    const sg=side==='L'?1:side==='R'?-1:0,mirror=side==='R';
    const ent={side,meshes:[],proxies:[],mat:matFor(layer),dark:null,bone:null};
    const items=[],prox=[],darks=[];
    const rad=layer==='bone'?1:layer==='lig'?.78:.62;
    let k=0;
    const pt=(x,y,t,kk,tf)=>{let p=[x,y];if(tf)p=applyTF(tf,x,y);if(mirror)p[0]=400-p[0];const m=mapper(p[0],p[1],t,kk);return new V3(m[0],m[1],m[2]);};
    const tubeRadius=w=>layer==='bone'?w/2*1.2:layer==='lig'?w*.5*.85+.4:w*.5*.8+.5;
    const addTube=(pts,r,radial,caps,dash)=>{
      const mk=(rr,rd)=>{
        if(dash){const g=dashPieces(pts).map(pc=>tubeGeo(pc,rr,rd)).filter(Boolean);return g.length?mergeGeos(g):null;}
        return tubeGeo(pts,rr,rd,caps);
      };
      const g=mk(r,radial);if(g)items.push(g);
      if(layer!=='bone'){const hg=mk(Math.max(r,3.6),4);if(hg)prox.push(hg);}
    };
    if(layer==='muscle'){
      for(const st of MUSC[def.id]){
        const r=stripGeo(st.n,st.h,sg===0?1:sg);
        if(r.belly)items.push(r.belly);if(r.tendon)darks.push(r.tendon);
      }
    }else if(!CUSTOM[def.id]){
      for(const part of def.parts){
        const tf=part.tf?parseTF(part.tf):null,sc=tf?tf.sc:1;
        for(const p of part.prims){
          const kk=k++;
          if(p.hole)continue;
          if(p.t==='l'){
            const [x1,y1,x2,y2]=p.a,w=p.w*sc,r=layer==='bone'?w/2*1.2:tubeRadius(p.w*sc);
            if(layer==='bone'){items.push(capsuleGeo(pt(x1,y1,0,kk,tf),pt(x2,y2,1,kk,tf),r));}
            else{const L=Math.hypot(x2-x1,y2-y1),n=Math.max(2,Math.ceil(L/8)),pts=[];
              for(let i=0;i<=n;i++){const t=i/n;pts.push(pt(x1+(x2-x1)*t,y1+(y2-y1)*t,t,kk,tf));}addTube(pts,r,layer==='lig'?6:5,true,p.dash);}
          }else if(p.t==='s'){
            const sub=parsePath(p.d)[0],poly=densify(sub,8);
            let tot=0;const cum=[0];for(let i=1;i<poly.length;i++){tot+=Math.hypot(poly[i][0]-poly[i-1][0],poly[i][1]-poly[i-1][1]);cum.push(tot);}
            const pts=poly.map((q,i)=>pt(q[0],q[1],tot?cum[i]/tot:0,kk,tf));
            addTube(pts,tubeRadius(p.w*sc),layer==='bone'?8:layer==='lig'?6:5,layer!=='nerve',p.dash);
          }else if(p.t==='c'){
            const c=pt(p.a[0],p.a[1],.5,kk,tf);items.push(new THREE.SphereGeometry(p.a[2]*sc,14,10).translate(c.x,c.y,c.z));
          }else if(p.t==='e'){
            const [x,y,rx,ry,rot]=p.a,c=pt(x,y,.5,kk,tf);
            const rz=ELLZ[def.id]||Math.min(rx,ry)*.85;const r=foot?[rx*sc,Math.min(rx,ry)*.9*sc,ry*.95*sc]:[rx*sc,ry*sc,rz*sc];
            items.push(ellGeo([c.x,c.y,c.z],r,foot?0:-(rot||0)*Math.PI/180));
          }else if(p.t==='r'){
            const [x,y,w,h]=p.a,c=pt(x+w/2,y+h/2,.5,kk,tf);
            const g=new THREE.CylinderGeometry(w*sc/2,w*sc/2,h*sc,14,1);g.scale(1,1,.86);g.translate(c.x,c.y,c.z);items.push(g);
          }else if(p.t==='p'){
            const subs=parsePath(p.d),th=(THICK[def.id]||8);
            for(const sub of subs){
              const poly=densify(sub,10),shp=new THREE.Shape();
              const q=poly.map(([x,y])=>{let a=[x,y];if(tf)a=applyTF(tf,x,y);if(mirror)a[0]=400-a[0];return a;});
              q.forEach(([x,y],i)=>i?shp.lineTo(x-200,470-y):shp.moveTo(x-200,470-y));
              const g=new THREE.ExtrudeGeometry(shp,{depth:th,bevelEnabled:false,curveSegments:6});
              const ps=g.attributes.position;
              for(let i=0;i<ps.count;i++){const x=ps.getX(i)+200,y=470-ps.getY(i),vz=ps.getZ(i);const m=mapper(x,y,.5,kk);ps.setXYZ(i,m[0],m[1],m[2]+vz-th/2);}
              g.computeVertexNormals();if(layer==='bone')smoothNormals(g,62);items.push(g);
            }
          }else if(p.t==='g'){
            const [x,y,rx,ry]=p.a,c=pt(x,y,.5,kk,tf),r=(rx+ry)/2*sc;
            const tr=Math.max(.7,p.w*.5*.8);
            if(r>12){
              items.push(new THREE.TorusGeometry(r,tr,5,32).translate(c.x,c.y,c.z));
              items.push(new THREE.TorusGeometry(r,tr,5,32).rotateX(Math.PI/2).translate(c.x,c.y,c.z));
              items.push(new THREE.TorusGeometry(r,tr,5,32).rotateY(Math.PI/2).translate(c.x,c.y,c.z));
            }else items.push(new THREE.TorusGeometry(r,tr+.4,6,20).rotateX(Math.PI/2).translate(c.x,c.y,c.z));
          }
        }
      }
    }else{
      for(const p of CUSTOM[def.id](sg)){
        if(p.t==='ell')items.push(ellGeo(p.c,p.r,0,18));
        else if(p.t==='cap')items.push(capsuleGeo(new V3(...p.a.slice(0,3)),new V3(...p.a.slice(3)),p.r));
        else if(p.t==='tube'){const g=tubeGeo(p.pts.map(q=>new V3(q[0],q[1]-470+470,q[2])),p.r,8,true);if(g)items.push(g);}
        else if(p.t==='tor'){const g=new THREE.TorusGeometry(p.R,p.r,6,18,p.arc);if(!p.face)g.rotateX(Math.PI/2);g.rotateY(p.rot||0);g.translate(...p.c);items.push(g);}
      }
    }
    if(EXTRA[def.id]){
      for(const p of EXTRA[def.id](sg)){
        const g=p.t==='cap'?capsuleGeo(new V3(...p.a.slice(0,3)),new V3(...p.a.slice(3)),p.r):new THREE.SphereGeometry(p.r,12,8).translate(...p.a);
        (p.mat==='dark'?darks:items).push(g);
      }
    }
    // 메쉬 만들기
    const finish=(geoList,mat,isProxy)=>{
      if(!geoList.length)return null;
      const g=mergeGeos(geoList);
      const meta={id:def.id,side,layer,proxy:isProxy,norm:layer==='muscle'||def.id==='phalanges_h'};
      if(soft){
        const m=makeSoft(g,SKIN[def.id]||'trunk',side,mat,meta);return m;
      }
      const bn=boneFor(BONE[def.id],side),m=new THREE.Mesh(g,mat);
      m.position.copy(REST[bn]).multiplyScalar(-1);Object.assign(m.userData,meta);rig[bn].add(m);ent.bone=bn;return m;
    };
    const m1=finish(items,ent.mat,false);if(m1){ent.meshes.push(m1);pickables.push(m1);}
    if(darks.length){ent.dark=matFor(layer,true);const md=finish(darks,ent.dark,false);if(md){ent.meshes.push(md);pickables.push(md);}}
    if(prox.length){const mp=finish(prox,hitMat,true);if(mp){ent.proxies.push(mp);pickables.push(mp);}}
    st.sides[side]=ent;
  }
}

/* ---------- 몸 겉모습(피부) : 투명 X-ray ↔ 불투명 사람 모습 ---------- */
const skinMats=[];
function skinMat(tone=0xd6aa8e){
  const m=new THREE.ShaderMaterial({
    uniforms:{col:{value:new THREE.Color(0x7d9bbd)},tone:{value:new THREE.Color(tone)},op:{value:.55},s:{value:0}},
    transparent:true,depthWrite:false,side:THREE.DoubleSide,
    vertexShader:'varying vec3 vN;varying vec3 vV;void main(){vN=normalize(normalMatrix*normal);vec4 mv=modelViewMatrix*vec4(position,1.);vV=-mv.xyz;gl_Position=projectionMatrix*mv;}',
    fragmentShader:'uniform vec3 col;uniform vec3 tone;uniform float op;uniform float s;varying vec3 vN;varying vec3 vV;'+
      'void main(){vec3 n=normalize(vN),v=normalize(vV);if(dot(n,v)<0.)n=-n;float f=1.-dot(n,v);'+
      'float xr=op*(0.07+0.93*pow(f,2.4));'+
      'float d=.34+.62*max(dot(n,normalize(vec3(.45,.75,.65))),0.)+.2*max(dot(n,normalize(vec3(-.65,-.25,.45))),0.);'+
      'vec3 sc=tone*d+vec3(.5,.36,.32)*pow(f,3.)*.25;'+
      'gl_FragColor=vec4(mix(col,sc,s),mix(xr,1.,s));}'
  });
  skinMats.push(m);return m;
}
function taperGeo(p1,p2,r1,r2,radial=18,rings=12){
  const a=new V3(...p1),b=new V3(...p2),T=new V3().subVectors(b,a).normalize();
  const N=Math.abs(T.y)<.9?new V3(0,1,0).cross(T).normalize():new V3(1,0,0).cross(T).normalize(),B=new V3().crossVectors(T,N);
  const pos=[],idx=[];
  for(let i=0;i<=rings;i++){const t=i/rings,c=a.clone().lerp(b,t),r=r1+(r2-r1)*t;
    for(let j=0;j<radial;j++){const an=j/radial*Math.PI*2;pos.push(c.x+(N.x*Math.cos(an)+B.x*Math.sin(an))*r,c.y+(N.y*Math.cos(an)+B.y*Math.sin(an))*r,c.z+(N.z*Math.cos(an)+B.z*Math.sin(an))*r);}}
  for(let i=0;i<rings;i++)for(let j=0;j<radial;j++){const q=i*radial+j,q2=i*radial+(j+1)%radial,q3=(i+1)*radial+j,q4=(i+1)*radial+(j+1)%radial;idx.push(q,q3,q2,q2,q3,q4);}
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setIndex(idx);g.computeVertexNormals();return g;
}
// 단면 행(row)을 Catmull-Rom으로 부드럽게 보간
const crs=(a,b,c,d,t)=>.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t);
function smoothRows(rows,step){
  const out=[],n=rows.length,k=rows[0].length;
  for(let i=0;i<n-1;i++){
    const r0=rows[Math.max(0,i-1)],r1=rows[i],r2=rows[i+1],r3=rows[Math.min(n-1,i+2)];
    const m=Math.max(1,Math.round(Math.abs(r2[0]-r1[0])/step));
    for(let s=0;s<m;s++){const t=s/m,row=[];for(let j=0;j<k;j++)row.push(crs(r0[j],r1[j],r2[j],r3[j],t));out.push(row);}
  }
  out.push(rows[n-1].slice());return out;
}
function stitch(pos,nr,R){
  const idx=[];
  for(let i=0;i<nr-1;i++)for(let j=0;j<R;j++){const a=i*R+j,b=i*R+(j+1)%R,c=(i+1)*R+j,d=(i+1)*R+(j+1)%R;idx.push(a,b,c,b,d,c);}
  for(const [ri,top] of [[0,1],[nr-1,0]]){
    let cx=0,cy=0,cz=0;for(let j=0;j<R;j++){const q=(ri*R+j)*3;cx+=pos[q];cy+=pos[q+1];cz+=pos[q+2];}
    const ci=pos.length/3;pos.push(cx/R,cy/R,cz/R);
    for(let j=0;j<R;j++){const a=ri*R+j,b=ri*R+(j+1)%R;top?idx.push(b,a,ci):idx.push(a,b,ci);}
  }
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setIndex(idx);g.computeVertexNormals();return g;
}
const spw=(v,e)=>Math.sign(v)*Math.pow(Math.abs(v),e);
// 세로 방향(y) 단면 loft. row=[SVG y, 중심 x, 앞 z, 뒤 z, 반폭 x, 초타원 지수]
function ringsGeo(rows,o={}){
  const R=o.R||28,e=smoothRows(rows,o.step||10),pos=[];
  for(const [y,cx,zf,zb,rx,n=2.3] of e){
    const ex=2/n,cz=(zf+zb)/2,dz=(zf-zb)/2;
    for(let j=0;j<R;j++){const an=j/R*Math.PI*2;pos.push(cx+rx*spw(Math.cos(an),ex),470-y,cz+dz*spw(Math.sin(an),ex));}
  }
  return stitch(pos,e.length,R);
}
// 앞뒤(z) 방향 loft (발). row=[z, 중심 x, 반폭, 높이, 초타원 지수]
function footGeo(rows,o={}){
  const R=o.R||24,e=smoothRows(rows,o.step||6),pos=[];
  for(const [z,cx,hw,h,n=2.4] of e){
    for(let j=0;j<R;j++){const an=j/R*Math.PI*2,c=Math.cos(an),s=Math.sin(an);
      const sn=s>0?spw(s,2/2.2):-Math.pow(-s,2/5.5);
      pos.push(cx+hw*spw(c,2/n),FLOOR_Y+.4+h*(1+sn)/2,z);}
  }
  return stitch(pos,e.length,R);
}
const SKIN_TONE=0xd6aa8e,HAIR_TONE=0x2b201b,DARK_TONE=0x1d1a1a;
// 몸통·팔·다리 단면표 (SVG y 기준, 오른쪽은 x 부호만 뒤집음)
const BODY_ROWS={
  neck:[[112,0,18,-32,26],[130,0,20,-34,27],[150,0,24,-38,32],[166,0,34,-46,48]],
  torso:[[140,0,16,-26,20,2.2],[154,0,24,-40,38,2.3],[164,0,36,-48,62,2.4],[174,0,52,-56,82,2.5],[186,0,60,-60,90,2.6],[204,0,62,-64,92,2.6],[230,0,62,-68,82,2.5],[262,0,62,-66,76,2.4],[300,0,56,-60,68,2.3],[346,0,50,-54,62,2.2],[385,0,54,-52,74,2.2],[420,0,56,-60,88,2.3],[455,0,54,-66,92,2.3],[480,0,48,-60,86,2.3],[505,0,38,-46,62,2.2],[525,0,24,-28,26,2]],
  arm:[[160,78,14,-20,15],[172,82,22,-28,23],[186,89,28,-34,30],[210,95,27,-33,31],[250,98,25,-29,27],[290,101,23,-28,25],[330,104,21,-26,23],[358,106,19,-24,24],[385,109,19,-24,22],[420,113,17,-22,20],[460,118,15,-19,17],[490,122,13,-18,16,2.1],[516,123,12,-17,16,2.1]],
  palm:[[496,118,6,-12,16,2.2],[510,121,7,-13,22,2.2],[528,118,6,-12,21,2.2],[545,116,5,-11,18,2.2],[554,115,3,-9,13,2]],
  leg:[[436,38,34,-38,34],[458,42,48,-50,44],[490,42,52,-50,46],[540,38,50,-48,45],[600,32,42,-42,38],[650,28,34,-36,31],[684,27,31,-33,29],[700,27,27,-33,27.5],[735,27,24,-38,26],[780,28,22,-32,23.5],[820,28,20,-26,22],[846,28,19,-22,23],[866,28,18,-20,23]],
  head:[[4,0,8,-20,7,2],[10,0,22,-32,24,2.2],[22,0,34,-47,36,2.2],[40,0,40,-58,42,2.3],[60,0,46,-58,43,2.3],[78,0,50,-54,41,2.3],[94,0,48,-44,37,2.3],[108,0,45,-34,33,2.3],[122,0,40,-26,27,2.3],[134,0,32,-20,18,2.2],[142,0,18,-12,8,2]],
  hair:[[0,0,10,-24,9,2],[6,0,25,-37,27,2.2],[18,0,33,-52,41,2.2],[36,0,34,-62,45,2.3],[56,0,40,-63,46,2.3],[72,0,44,-60,44,2.3],[86,0,40,-52,40,2.3],[98,0,30,-44,33,2.3],[104,0,20,-36,22,2]],
  foot:[[-20,27,14,22],[-13,27,18,36],[-4,27,21,48],[10,27,22,44],[26,27,24,32],[44,27,27,22],[60,27,27,15],[68,27,25,11],[74,27,20,7]]
};
const mir=(rows,sx)=>rows.map(r=>[r[0],r[1]*sx,...r.slice(2)]);
function buildSkin(){
  const add=(geo,spec,side,rigidBone,tone,order=-1)=>{
    const mat=skinMat(tone);
    if(rigidBone){const m=new THREE.Mesh(geo,mat);m.position.copy(REST[rigidBone]).multiplyScalar(-1);m.renderOrder=order;rig[rigidBone].add(m);skinMeshes.push(m);}
    else{const m=makeSoft(geo,spec,side,mat,{skin:true});m.renderOrder=order;skinMeshes.push(m);}
  };
  const ell=(c,r)=>ellGeo(c,r,0,18);
  const merge=a=>mergeGeos(a);
  // 머리: 두개골 + 코 + 귀 + 눈/눈썹/입 + 짧은 머리
  add(merge([ringsGeo(BODY_ROWS.head,{R:36,step:8}),ell([0,470-92,52],[6.5,14,10]),ell([43,470-74,-8],[4.5,13,9]),ell([-43,470-74,-8],[4.5,13,9]),ell([0,470-104,46],[8,4,5]),ell([0,470-120,44],[12,5,5])]),null,null,'head',SKIN_TONE);
  add(merge([ell([15,470-76,50.5],[6,3.2,2.5]),ell([-15,470-76,50.5],[6,3.2,2.5]),ell([15,470-67,49],[8,1.6,2.4]),ell([-15,470-67,49],[8,1.6,2.4]),ell([0,470-113,45],[10,1.3,2])]),null,null,'head',DARK_TONE,-1);
  add(ringsGeo(BODY_ROWS.hair,{R:36,step:8}),null,null,'head',HAIR_TONE);
  // 목·몸통
  add(ringsGeo(BODY_ROWS.neck,{R:24}),'trunk','M',null,SKIN_TONE);
  add(ringsGeo(BODY_ROWS.torso,{R:36,step:9}),'trunk','M',null,SKIN_TONE);
  // 가슴근육
  add(merge([ell([36,470-214,52],[32,22,11]),ell([-36,470-214,52],[32,22,11])]),null,null,'chest',SKIN_TONE);
  for(const [s,sx] of [['L',1],['R',-1]]){
    add(ringsGeo(mir(BODY_ROWS.arm,sx),{R:28}),'arm2',s,null,SKIN_TONE);
    // 손: 손바닥 + 손가락 5개
    const P=(x,y,z=-3)=>new V3(sx*x,470-y,z);
    const hand=[ringsGeo(mir(BODY_ROWS.palm,sx),{R:20,step:8})];
    [[125.8,543.6,127,586,4.3],[117.6,547,118.5,595,4.5],[110.3,544,107.8,589,4.2],[103.7,538.6,100.4,574.7,3.8]].forEach(([x1,y1,x2,y2,r])=>hand.push(capsuleGeo(P(x1,y1),P(x2,y2),r,8)));
    hand.push(capsuleGeo(P(123,507),P(136,533),6.2,8),capsuleGeo(P(136,533),P(146,563),5,8));
    add(merge(hand),'hand',s,null,SKIN_TONE);
    // 다리 + 무릎뼈 볼록
    add(ringsGeo(mir(BODY_ROWS.leg,sx),{R:28,step:12}),'leg:380:450',s,null,SKIN_TONE);
    add(ell([sx*27,470-678,29],[13,15,6]),null,null,'shin'+s,SKIN_TONE);
    // 발 + 발가락
    const ft=[footGeo(BODY_ROWS.foot.map(r=>[r[0],sx*r[1],...r.slice(2)]))];
    [[5,60,90,7.5],[18,62,86,5.6],[29,62,83,5.1],[40,61,80,4.6],[50,60,77,4.2]].forEach(([x,z1,z2,r])=>ft.push(capsuleGeo(new V3(sx*x,FLOOR_Y+r+.4,z1),new V3(sx*x,FLOOR_Y+r*.85+.4,z2),r,8)));
    add(merge(ft),null,null,'foot'+s,SKIN_TONE);
  }
}

/* ---------- 선택 · 강조 ---------- */
function stressLv(id,side){
  const m=state.stress;if(!m)return 0;
  return Math.max(m[id+':'+side]||0,m[id+':B']||0);
}
function applyStyle(){
  const hasSel=state.sel!=null,hasStress=state.stress&&Object.keys(state.stress).length>0;
  for(const id in struct3){
    const st=struct3[id],layer=st.def.layer,on0=state.layers[layer];
    for(const side in st.sides){
      const e=st.sides[side];
      const sel=state.sel===id,lv=stressLv(id,side),on=on0||(layer==='muscle'&&(sel||lv>0));
      e.meshes.forEach(m=>{m.visible=on;});
      let col=LAYER_COL[layer],op=1,em=0x000000;
      if(sel){col=SEL_COL;em=0x7a1236;}
      else if(lv){col=STRESS_COL[lv];em=lv===3?0x6a0a0a:0x4a2a00;}
      else{
        if(hasSel)op=.12;else if(hasStress)op=.26;
        if(layer==='bone')op*=state.boneOp;
        if(layer==='muscle')op*=state.muscleOp;
      }
      if(!sel&&!lv&&ALPHA[id])op*=ALPHA[id];
      e.mat.color.setHex(col);e.mat.opacity=op;e.mat.transparent=op<.999;e.mat.depthWrite=op>.45;
      if(e.mat.emissive)e.mat.emissive.setHex(em);
      if(e.dark){e.dark.opacity=Math.min(1,op+.1);e.dark.transparent=op<.999;}
    }
  }
  const eff=state.skinOp*((hasSel||hasStress)?.3:1),solid=state.skin&&eff>.97;
  state.skinSolid=solid;
  skinMats.forEach(m=>{m.uniforms.s.value=eff;m.transparent=!solid;m.depthWrite=solid;});
  skinMeshes.forEach(m=>m.visible=state.skin);
  updateMarkers();
}

/* ---------- 마커 (부상 기록) ---------- */
let markerTex;
function glowTex(){
  const c=document.createElement('canvas');c.width=c.height=64;const g=c.getContext('2d');
  const gr=g.createRadialGradient(32,32,2,32,32,30);gr.addColorStop(0,'rgba(255,255,255,1)');gr.addColorStop(.35,'rgba(255,255,255,.75)');gr.addColorStop(1,'rgba(255,255,255,0)');
  g.fillStyle=gr;g.fillRect(0,0,64,64);return new THREE.CanvasTexture(c);
}
const INJ_COL={1:0xffc83d,2:0xff8a1f,3:0xff2d2d};
function centerOf(id,side){
  const st=struct3[id];if(!st)return null;
  const sides=side&&st.sides[side]?[side]:Object.keys(st.sides);
  const box=new THREE.Box3();let any=false;
  for(const sd of sides)for(const m of st.sides[sd].meshes){if(m.userData.proxy)continue;
    modelRoot.updateMatrixWorld(true);box.expandByObject(m);any=true;}
  return any?box:null;
}
function updateMarkers(){
  if(!markerGroup)return;
  while(markerGroup.children.length)markerGroup.remove(markerGroup.children[0]);
  for(const inj of state.injuries){
    if(inj.status==='healed'&&!inj.showHealed)continue;
    const sides=inj.side==='B'?['L','R']:[inj.side];
    for(const sd of sides){
      const bx=centerOf(inj.struct,struct3[inj.struct]&&struct3[inj.struct].sides.M?'M':sd);if(!bx)continue;
      const c=bx.getCenter(new V3());
      const sp=new THREE.Sprite(new THREE.SpriteMaterial({map:markerTex,color:INJ_COL[inj.severity||2],depthTest:false,transparent:true,opacity:.95}));
      sp.position.copy(c);sp.scale.setScalar(.55);sp.renderOrder=20;sp.userData.injId=inj.id;markerGroup.add(sp);
    }
  }
}

/* ---------- 자세 ---------- */
const cur={},tgt={},rootCur={r:[0,0,0],p:[0,0,0],lift:0},rootTgt={r:[0,0,0],p:[0,0,0],lift:0,bar:false};
let barMesh=null;
const GROUND=[ // 접지 판정용 표면 점 (뼈 이름, 휴식 좌표 px)
  ['footL',[28,-413,-44]],['footL',[28,-413,88]],['footR',[-28,-413,-44]],['footR',[-28,-413,88]],
  ['head',[0,410,-52]],['chest',[0,240,-58]],['chest',[62,285,-52]],['chest',[-62,285,-52]],['hips',[0,40,-52]],['hips',[40,20,-40]],['hips',[-40,20,-40]],
  ['thighL',[44,-60,-26]],['thighR',[-44,-60,-26]],['handL',[116,-50,10]],['handR',[-116,-50,10]],
  // 엎드린 자세(푸시업·플랭크)용 앞면 점
  ['chest',[0,240,58]],['hips',[0,40,50]],['thighL',[44,-60,48]],['thighR',[-44,-60,48]],['head',[0,410,50]],['shinL',[27,-215,32]],['shinR',[-27,-215,32]]
];
function poseAnglesFrom(pose){
  const t={};boneNames.forEach(n=>t[n]=[0,0,0]);
  for(const n in (pose.j||{}))if(t[n])t[n]=pose.j[n].map(v=>v*Math.PI/180);
  return t;
}
let tween=null;
function applyAngles(){
  for(const n of boneNames){const a=cur[n];rig[n].rotation.set(a[0],a[1],a[2]);}
  rig.hips.position.set(REST.hips.x+rootCur.p[0],REST.hips.y+rootCur.p[1],REST.hips.z+rootCur.p[2]);
  rig.hips.rotation.set(cur.hips[0]+rootCur.r[0],cur.hips[1]+rootCur.r[1],cur.hips[2]+rootCur.r[2]);
  // 접지
  modelRoot.position.y=0;modelRoot.updateMatrixWorld(true);
  let low=1e9;const T=new THREE.Matrix4(),v=new V3();
  for(const [bn,p] of GROUND){T.makeTranslation(-REST[bn].x,-REST[bn].y,-REST[bn].z);const m=new THREE.Matrix4().multiplyMatrices(rig[bn].matrixWorld,T);v.set(...p).applyMatrix4(m);low=Math.min(low,v.y);}
  modelRoot.position.y=FLOOR_Y*S-low+(rootCur.lift||0)*S;
  placeBar();
  skinUpdate();updateMarkers();
}
// 매달리기 동작(턱걸이)용 철봉: 두 손 위치에 맞춰 가로로 놓는다
function placeBar(){
  if(!barMesh){barMesh=new THREE.Mesh(new THREE.CylinderGeometry(.045,.045,2.6,14),new THREE.MeshStandardMaterial({color:0xc4cfdb,roughness:.4,metalness:.6}));barMesh.rotation.z=Math.PI/2;scene.add(barMesh);}
  barMesh.visible=!!rootTgt.bar;if(!rootTgt.bar)return;
  modelRoot.updateMatrixWorld(true);
  const a=rig.handL.localToWorld(new V3(116,-62,-3).sub(REST.handL)),b=rig.handR.localToWorld(new V3(-116,-62,-3).sub(REST.handR));
  barMesh.position.copy(a.add(b).multiplyScalar(.5));
}
function setPose(pose,animate=true,opt={}){
  const a=poseAnglesFrom(pose||{});
  const rp=(pose&&pose.root)||{};
  rootTgt.r=(rp.r||[0,0,0]).map(v=>v*Math.PI/180);rootTgt.p=rp.p||[0,0,0];rootTgt.lift=rp.lift||0;rootTgt.bar=!!rp.bar;
  const from={},rf={r:rootCur.r.slice(),p:rootCur.p.slice(),lift:rootCur.lift};
  boneNames.forEach(n=>from[n]=cur[n].slice());
  if(!animate){boneNames.forEach(n=>cur[n]=a[n].slice());rootCur.r=rootTgt.r.slice();rootCur.p=rootTgt.p.slice();rootCur.lift=rootTgt.lift;applyAngles();if(opt.view)frameBody(opt.view,0);return;}
  tween={t0:performance.now(),dur:750,from,rf,to:a,view:opt.view};
}
function stepTween(now){
  if(!tween)return;
  let k=Math.min(1,(now-tween.t0)/tween.dur);const e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2;
  for(const n of boneNames)cur[n]=tween.from[n].map((v,i)=>v+(tween.to[n][i]-v)*e);
  rootCur.r=tween.rf.r.map((v,i)=>v+(rootTgt.r[i]-v)*e);rootCur.p=tween.rf.p.map((v,i)=>v+(rootTgt.p[i]-v)*e);rootCur.lift=tween.rf.lift+(rootTgt.lift-tween.rf.lift)*e;
  applyAngles();if(k>=1){const v=tween.view;tween=null;if(v)frameBody(v);}
}

/* ---------- 카메라 (궤도) ---------- */
const cam={theta:0,phi:1.4,dist:17,target:new V3(0,.2,0)},camTo=null;
let camTween=null;
function placeCamera(){
  const s=Math.sin(cam.phi),x=cam.target.x+cam.dist*s*Math.sin(cam.theta),y=cam.target.y+cam.dist*Math.cos(cam.phi),z=cam.target.z+cam.dist*s*Math.cos(cam.theta);
  camera.position.set(x,y,z);camera.lookAt(cam.target);
}
const VIEWS={front:[0,1.42],back:[Math.PI,1.42],left:[Math.PI/2,1.42],right:[-Math.PI/2,1.42],top:[0,.18]};
function flyCam(to,ms=600){
  if(tween)tween.view=null;
  const from={theta:cam.theta,phi:cam.phi,dist:cam.dist,tx:cam.target.x,ty:cam.target.y,tz:cam.target.z};
  // theta는 가까운 방향으로 회전
  let dt=to.theta-from.theta;if(to.theta!==undefined){dt=((dt+Math.PI)%(2*Math.PI)+2*Math.PI)%(2*Math.PI)-Math.PI;}
  camTween={t0:performance.now(),dur:Math.max(1,ms),from,to:{theta:from.theta+dt,phi:to.phi??from.phi,dist:to.dist??from.dist,tx:to.tx??from.tx,ty:to.ty??from.ty,tz:to.tz??from.tz}};
}
function frameBody(viewName,ms=700){
  modelRoot.updateMatrixWorld(true);
  const box=new THREE.Box3();
  for(const m of skinMeshes){m.geometry.boundingBox=null;box.expandByObject(m);}
  if(box.isEmpty())return;
  const c=box.getCenter(new V3()),sz=box.getSize(new V3());
  const v=VIEWS[viewName]||[cam.theta,cam.phi];
  const ext=Math.max(sz.y,sz.x*1.15,sz.z*1.15);
  flyCam({theta:v[0],phi:v[1],dist:Math.min(28,Math.max(7,ext*1.95+2.2)),tx:c.x,ty:c.y,tz:c.z},ms);
}
function stepCam(now){
  if(!camTween)return;
  const t=camTween;let k=Math.min(1,(now-t.t0)/t.dur);const e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2;
  const l=(a,b)=>a+(b-a)*e;
  cam.theta=l(t.from.theta,t.to.theta);cam.phi=l(t.from.phi,t.to.phi);cam.dist=l(t.from.dist,t.to.dist);
  cam.target.set(l(t.from.tx,t.to.tx),l(t.from.ty,t.to.ty),l(t.from.tz,t.to.tz));
  placeCamera();if(k>=1)camTween=null;
}

/* ---------- 입력 ---------- */
let cb={pick:()=>{},hover:()=>{}};
const ray=new THREE.Raycaster(),mouse=new THREE.Vector2();
function pickAt(cx,cy){
  const r=canvas.getBoundingClientRect();mouse.set((cx-r.left)/r.width*2-1,-((cy-r.top)/r.height)*2+1);
  ray.setFromCamera(mouse,camera);
  const list=pickables.filter(m=>m.userData.proxy?state.layers[m.userData.layer]:m.visible);
  const hits=ray.intersectObjects(list,false);
  if(!hits.length)return null;
  if(state.skinSolid){const sh=ray.intersectObjects(skinMeshes,false);if(sh.length&&sh[0].distance<hits[0].distance-.03)return null;}
  // 가는 신경·인대(프록시)가 뼈보다 우선
  const pri=hits.find(h=>h.object.userData.proxy&&h.distance<hits[0].distance+1.2)||hits[0];
  return pri.object.userData;
}
function bindInput(){
  const ptrs=new Map();let moved=0,pinch0=0,mode='rot';
  canvas.addEventListener('contextmenu',e=>e.preventDefault());
  canvas.addEventListener('pointerdown',e=>{
    canvas.setPointerCapture(e.pointerId);ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(ptrs.size===1){moved=0;mode=(e.button===2||e.shiftKey)?'pan':'rot';}
    if(ptrs.size===2){const [a,b]=[...ptrs.values()];pinch0=Math.hypot(a.x-b.x,a.y-b.y);moved=99;}
    camTween=null;
  });
  canvas.addEventListener('pointermove',e=>{
    const p=ptrs.get(e.pointerId);
    if(!p){const h=pickAt(e.clientX,e.clientY);cb.hover(h,e);return;}
    const dx=e.clientX-p.x,dy=e.clientY-p.y;
    if(ptrs.size===1){
      moved+=Math.abs(dx)+Math.abs(dy);
      if(moved>4){
        if(mode==='rot'){cam.theta-=dx*.0085;cam.phi=Math.min(Math.PI-.05,Math.max(.05,cam.phi-dy*.0085));}
        else{const k=cam.dist*.0016,right=new V3().setFromMatrixColumn(camera.matrix,0),up=new V3().setFromMatrixColumn(camera.matrix,1);
          cam.target.addScaledVector(right,-dx*k).addScaledVector(up,dy*k);}
        placeCamera();
      }
    }else if(ptrs.size===2){
      ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});
      const [a,b]=[...ptrs.values()],d=Math.hypot(a.x-b.x,a.y-b.y);
      if(pinch0>0){cam.dist=Math.min(40,Math.max(1.2,cam.dist*pinch0/d));placeCamera();}
      pinch0=d;return;
    }
    ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});
  });
  const up=e=>{
    if(!ptrs.has(e.pointerId))return;const single=ptrs.size===1;ptrs.delete(e.pointerId);
    if(single&&moved<=4&&e.type==='pointerup'&&e.button===0)cb.pick(pickAt(e.clientX,e.clientY),e);
    if(ptrs.size<2)pinch0=0;
  };
  canvas.addEventListener('pointerup',up);canvas.addEventListener('pointercancel',up);
  canvas.addEventListener('pointerleave',()=>cb.hover(null));
  canvas.addEventListener('wheel',e=>{e.preventDefault();cam.dist=Math.min(40,Math.max(1.2,cam.dist*Math.exp(e.deltaY*.0015)));placeCamera();},{passive:false});
}

/* ---------- 초기화/루프 ---------- */
function resize(){
  const r=canvas.parentElement.getBoundingClientRect();if(!r.width||!r.height)return;
  renderer.setSize(r.width,r.height,false);camera.aspect=r.width/r.height;camera.updateProjectionMatrix();
}
function init(cv,callbacks){
  canvas=cv;cb=Object.assign(cb,callbacks||{});
  renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1));
  scene=new THREE.Scene();camera=new THREE.PerspectiveCamera(32,1,.1,200);scene.add(camera);
  scene.add(new THREE.HemisphereLight(0xdfe8f5,0x2a3340,.55));
  const hl=new THREE.DirectionalLight(0xffffff,.6);hl.position.set(.5,.8,1);camera.add(hl);
  const hb=new THREE.DirectionalLight(0xaec6ff,.3);hb.position.set(-.6,-.3,-.5);camera.add(hb);
  makeRig();
  // 바닥
  const fl=new THREE.Mesh(new THREE.CircleGeometry(4.2,48),new THREE.MeshBasicMaterial({color:0x1c2a3a,transparent:true,opacity:.55,side:THREE.DoubleSide}));
  fl.rotation.x=-Math.PI/2;fl.position.y=FLOOR_Y*S-.01;scene.add(fl);floorMesh=fl;
  const ring=new THREE.Mesh(new THREE.RingGeometry(4.15,4.2,64),new THREE.MeshBasicMaterial({color:0x3b5573,side:THREE.DoubleSide}));ring.rotation.x=-Math.PI/2;ring.position.y=FLOOR_Y*S-.005;scene.add(ring);
  for(const d of STRUCT)buildStruct(d);
  buildSkin();
  markerTex=glowTex();markerGroup=new THREE.Group();scene.add(markerGroup);
  boneNames.forEach(n=>cur[n]=[0,0,0]);
  applyAngles();applyStyle();
  bindInput();resize();placeCamera();
  window.addEventListener('resize',resize);new ResizeObserver(resize).observe(canvas.parentElement);
  const loop=now=>{stepTween(now);stepCam(now);renderer.render(scene,camera);requestAnimationFrame(loop);};
  requestAnimationFrame(loop);
}

return {
  init,state,applyStyle,setPose,
  struct:id=>struct3[id],
  select(id){state.sel=id;applyStyle();},
  setStress(m){state.stress=m;applyStyle();},
  setLayer(l,on){state.layers[l]=on;applyStyle();},
  setBoneOpacity(v){state.boneOp=v;applyStyle();},
  setMuscleOpacity(v){state.muscleOp=v;applyStyle();},
  setSkin(on){state.skin=on;applyStyle();},
  setSkinOpacity(v){state.skinOp=v;applyStyle();},
  setInjuries(list){state.injuries=list;updateMarkers();},
  view(name){frameBody(name);},
  focus(id,side){
    const bx=centerOf(id,side);if(!bx)return;
    const c=bx.getCenter(new V3()),sz=bx.getSize(new V3()),m=Math.max(sz.x,sz.y,sz.z*.7,.6);
    flyCam({theta:cam.theta,phi:cam.phi,dist:Math.min(17,Math.max(2.6,m*2.4+1.2)),tx:c.x,ty:c.y,tz:c.z});
  },
  focusMany(ids){
    const bx=new THREE.Box3();ids.forEach(id=>{const b=centerOf(id);if(b)bx.union(b);});if(bx.isEmpty())return;
    const c=bx.getCenter(new V3()),sz=bx.getSize(new V3()),m=Math.max(sz.x,sz.y,sz.z*.7,.6);
    flyCam({theta:cam.theta,phi:cam.phi,dist:Math.min(17,Math.max(2.6,m*1.9+1.2)),tx:c.x,ty:c.y,tz:c.z});
  },
  reset(){frameBody();},
  zoom(f){cam.dist=Math.min(40,Math.max(1.2,cam.dist*f));placeCamera();},
  shot(){return canvas.toDataURL('image/png');},
  centerOf,
  get camState(){return cam;}
};
})();
