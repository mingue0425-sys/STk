/* 2D 앞모습 좌표 → 3D 변환 메타데이터.
   좌표 규약: 월드 X = svgX-200, Y = 470-svgY, Z = 앞(+)/뒤(-) (단위 px, 렌더 시 ×0.01).
   z(x,y,t,k): x,y=SVG 좌표(좌우 대칭 복제 후), t=경로 진행률(0~1), k=구조물 내 도형 번호. */
"use strict";
const sstep=(a,b,x)=>{const t=Math.min(1,Math.max(0,(x-a)/(b-a)));return t*t*(3-2*t);};
const interp=(tb,y)=>{
  if(y<=tb[0][0])return tb[0][1];
  for(let i=1;i<tb.length;i++){if(y<=tb[i][0]){const a=tb[i-1],b=tb[i];return a[1]+(b[1]-a[1])*(y-a[0])/(b[0]-a[0]);}}
  return tb[tb.length-1][1];
};
// 시상면에서 본 척추 중심의 앞뒤 위치 (경추 전만 · 흉추 후만 · 요추 전만)
const SPINE=[[100,-4],[112,-5],[138,-3],[160,-10],[170,-16],[200,-28],[235,-38],[270,-34],[295,-26],[320,-14],[350,-6],[375,-10],[400,-24],[440,-28],[462,-22]];
const zS=y=>interp(SPINE,y);
const RIBZE=[30,38,44,46,47,47,46,44,42,40,10,2];
const ribZ=(x,y,t,k)=>{const yv=170+10.8*k,zb=zS(yv)-10;return zb+(RIBZE[k]-zb)*Math.sin(Math.PI/2*t);};
const FLOOR_Y=-417;   // 발 높이(월드 px). 발목 높이 약 41px
function footMap(x,y,zl,plantar){
  if(y<=846)return [x-200,470-y,zl];
  const d=y-846,Z=-6+d*0.95,h=plantar?3:Math.max(41-0.62*d,3.5);
  return [x-200,FLOOR_Y+h,Z];
}
const legfoot=(f,plantar)=>(x,y,t,k)=>footMap(x,y,f(x,y,t,k),plantar);
const adx=x=>Math.abs(x-200);

const Z={
  scapula:(x,y,t,k)=>{const d=adx(x);return k===1?-34+(d-68)*.75:k===2?-20+(d-68)*2.7:-48+40*sstep(40,85,d);},
  cspine:(x,y,t,k)=>zS(y)+((k%2)?-9:0),
  tspine:(x,y)=>zS(y),
  lspine:(x,y,t,k)=>zS(y)+((k%2)?-10:0),
  sacrum:(x,y)=>zS(y)-2, coccyx:(x,y)=>zS(y)+4,
  pelvis:(x,y,t,k)=>{const d=adx(x);
    if(k===0)return -34+66*sstep(14,74,d);
    if(k===1)return 0;
    if(k===2)return (y-446)*1.6;
    if(k===3)return 30-(d-6)*1.9;
    if(k===4)return -(y-450)*.65;
    return 8;},
  pubicsym:()=>32,
  ribs:ribZ, intercostal:ribZ,
  costal:(x,y,t,k)=>RIBZE[k]+(46-RIBZE[k])*t,
  sternum:(x,y)=>40+(y-166)*.14,
  clavicle:(x,y,t)=>34-42*t,
  skull:()=>-6,
  face:(x,y)=>34-.012*Math.pow(adx(x),2),
  mandible:(x,y)=>Math.max(-6,-6+36*(1-Math.pow(adx(x)/28,2))),
  humerus:()=>-3, radius:()=>-3, ulna:()=>-3, carpals:()=>-3, metacarpals:()=>-3, phalanges_h:()=>-3,
  femur:(x,y,t,k)=>[0,2,-6,-6,4,0,0][k]+(k===4?(y-470)/178*2:0),
  patella:()=>18,
  tibia:(x,y,t,k)=>k===2?9:0,
  fibula:()=>-6,
  tarsals:()=>0, metatarsals:()=>0, phalanges_f:()=>0,
  // 인대
  all:(x,y)=>zS(y)+13,
  sc:()=>34, ac:()=>-8, cc:()=>4, ca:(x,y,t)=>10-18*t, gh:()=>-3,
  ucl_e:()=>-3, rcl_e:()=>-3, annular:()=>-3, iom_arm:()=>-3, fr:()=>3,
  inguinal:()=>33, si:()=>-24,
  iliofem:(x,y)=>32-(y-408)*.58, pubofem:(x,y)=>24-(y-452)*1.5,
  acl:()=>-6, pcl:()=>-10, mcl:()=>2, lcl:()=>2, patellar:(x,y)=>18-(y-672)*.24, menisci:()=>0,
  syndesmosis:()=>8, iom_leg:()=>-3, atfl:()=>-2, cfl:()=>-4, deltoid:()=>-2,
  // 신경
  brain:()=>0, trigeminal:(x,y,t)=>-10+48*t,
  cord:(x,y)=>zS(y)-14, spinalnerves:(x,y)=>zS(y)-12,
  vagus:(x,y)=>zS(y)+16, phrenic:(x,y)=>zS(y)+24,
  brachial:(x,y)=>-10+20*Math.sin(Math.PI*Math.min(1,Math.max(0,(adx(x)-14)/62))),
  axillary:()=>-8, msc:()=>4, median:()=>4,
  ulnar:(x,y)=>interp([[208,2],[300,-2],[340,-9],[356,-9],[380,0],[490,3],[600,3]],y),
  radial:(x,y)=>interp([[212,-8],[290,-12],[310,-6],[352,4],[430,2],[478,0],[512,-6]],y),
  lumbarplexus:()=>-8,
  femoral:(x,y)=>interp([[384,-4],[410,12],[442,26],[470,24],[560,18]],y),
  lfcn:(x,y)=>interp([[378,-4],[404,22],[420,30],[480,16],[560,4]],y),
  obturator:(x,y)=>interp([[386,-4],[454,8],[480,6],[558,6]],y),
  saphenous:(x,y)=>interp([[540,14],[690,8],[760,4],[846,0]],y),
  sacralplexus:()=>-18,
  sciatic:(x,y)=>interp([[406,-24],[440,-26],[490,-14],[616,-8]],y),
  tibial:(x,y)=>interp([[616,-8],[680,-12],[760,-10],[846,-10]],y),
  cfibular:(x,y)=>interp([[616,-8],[660,-2],[690,2],[700,6]],y),
  dfibular:(x,y)=>interp([[698,6],[760,10],[846,8]],y),
  sfibular:(x,y)=>interp([[698,6],[760,4],[846,4]],y)
};
// 발 쪽으로 이어지는 구조물은 지면 방향 좌표로 바꿔 준다
const MAP={
  tarsals:legfoot(Z.tarsals), metatarsals:legfoot(Z.metatarsals), phalanges_f:legfoot(Z.phalanges_f),
  atfl:legfoot(Z.atfl), cfl:legfoot(Z.cfl), deltoid:legfoot(Z.deltoid),
  saphenous:legfoot(Z.saphenous), dfibular:legfoot(Z.dfibular), sfibular:legfoot(Z.sfibular),
  tibial:legfoot(Z.tibial,true)
};
const FOOT=new Set(['tarsals','metatarsals','phalanges_f']);
const ELLZ={skull:50};
const ALPHA={iom_arm:.4,iom_leg:.4,deltoid:.7,iliofem:.8};
const THICK={sternum:9,scapula:7,pelvis:11,sacrum:26,coccyx:8,face:16,iom_arm:1.5,iom_leg:1.5,iliofem:2,deltoid:2};

// 뼈대에 단단히 붙는 구조물 (나머지는 관절 근처에서 부드럽게 휘는 스키닝)
const BONE={
  scapula:'chest',cspine:'neck',tspine:'chest',lspine:'spine',sacrum:'hips',coccyx:'hips',pelvis:'hips',pubicsym:'hips',
  ribs:'chest',costal:'chest',sternum:'chest',clavicle:'chest',skull:'head',face:'head',mandible:'head',
  humerus:'upperarm',radius:'forearm',ulna:'forearm',carpals:'hand',metacarpals:'hand',
  femur:'thigh',patella:'shin',tibia:'shin',fibula:'shin',tarsals:'foot',metatarsals:'foot',phalanges_f:'foot',
  sc:'chest',ac:'chest',cc:'chest',ca:'chest',gh:'upperarm',annular:'forearm',fr:'hand',inguinal:'hips',si:'hips',menisci:'shin',
  brain:'head',trigeminal:'head',intercostal:'chest'
};
const SKIN={
  phalanges_h:'hand',
  all:'trunk',cord:'trunk',spinalnerves:'trunk',vagus:'trunk',phrenic:'trunk',lumbarplexus:'trunk',sacralplexus:'trunk',
  brachial:'arm',axillary:'arm',msc:'arm',median:'arm',ulnar:'arm',radial:'arm',ucl_e:'arm',rcl_e:'arm',iom_arm:'arm',
  femoral:'leg:380:450',lfcn:'leg:380:450',obturator:'leg:400:470',saphenous:'leg:380:450',
  sciatic:'leg:400:450',tibial:'leg:400:450',cfibular:'leg:400:450',dfibular:'leg:400:450',sfibular:'leg:400:450',
  iliofem:'leg:436:462',pubofem:'leg:436:462',acl:'leg:380:450',pcl:'leg:380:450',mcl:'leg:380:450',lcl:'leg:380:450',
  patellar:'leg:380:450',syndesmosis:'leg:380:450',iom_leg:'leg:380:450',atfl:'leg:380:450',cfl:'leg:380:450',deltoid:'leg:380:450'
};

// 3D 전용 추가 도형 (spinous process 등). cap=캡슐(X1,Y1,Z1,X2,Y2,Z2,r), sph=구
const EXTRA={
  cspine:()=>{const a=[],W=[30,18,18,19,20,22,25];for(let k=0;k<7;k++){const y=114+k*8.4,z=zS(y);a.push({t:'cap',a:[0,470-y,z-W[k]*.42,0,470-y-7,z-W[k]*.42-9],r:2.1});}return a;},
  tspine:()=>{const a=[];for(let k=0;k<12;k++){const y=170+k*10.8,z=zS(y),w=24+k*.75;a.push({t:'cap',a:[0,470-y,z-w*.42,0,470-y-12,z-w*.42-10],r:2.5});}return a;},
  lspine:()=>{const a=[];for(let k=0;k<5;k++){const y=302+k*18,z=zS(y),w=36+k*.6;a.push({t:'cap',a:[0,470-y,z-w*.42,0,470-y-5,z-w*.42-10],r:3.6});}return a;},
  scapula:sg=>[{t:'cap',a:[sg*42,470-190,-50,sg*100,470-170,-12],r:3.4}],
  face:sg=>sg===0?[{t:'sph',a:[-14,470-74,33],r:7.5,mat:'dark'},{t:'sph',a:[14,470-74,33],r:7.5,mat:'dark'},{t:'sph',a:[0,470-89,40],r:3.4,mat:'dark'}]:[]
};
// 2D 도형 대신 3D로 직접 만든 구조물
const CUSTOM={
  brain:()=>[
    {t:'ell',c:[0,470-46,-4],r:[27,24,34]},
    {t:'ell',c:[0,470-78,-30],r:[17,9,15]},
    {t:'cap',a:[0,470-70,-14,0,470-110,-18],r:5}],
  menisci:sg=>[
    {t:'tor',c:[sg*16,470-688,-2],R:9,r:2.4,arc:5.0,rot:0},
    {t:'tor',c:[sg*39,470-688,-2],R:9,r:2.4,arc:5.0,rot:Math.PI}]
};
