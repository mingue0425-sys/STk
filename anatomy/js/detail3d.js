/* 3D 디테일 보강: 두개골·얼굴뼈(광대뼈·안와테·코뼈·치아)·아래턱뼈, 척추 가로돌기 */
"use strict";
(function(){
  const mirror=(f)=>[1,-1].flatMap(f);   // 좌우 대칭 복제
  /* ----- 얼굴뼈 ----- */
  CUSTOM.face=()=>{
    const it=[];
    it.push({t:'ell',c:[0,372,26],r:[17,12,15]});                 // 위턱뼈(상악)
    it.push({t:'ell',c:[0,388,32],r:[13,8,9]});                   // 미간·콧마루 쪽 뼈
    it.push({t:'cap',a:[0,392,36,0,384,47],r:2.4});               // 코뼈
    for(const s of [1,-1]){
      it.push({t:'ell',c:[s*24,386,28],r:[8,6,6]});              // 광대뼈
      it.push({t:'tube',pts:[[s*28,388,30],[s*35,392,18],[s*37,395,4],[s*34,397,-6]],r:2});   // 광대활
      it.push({t:'tor',c:[s*14,396,36],R:9,r:1.9,arc:6.283,rot:0,face:true});   // 안와(눈구멍) 테두리
    }
    // 위 치아
    for(let i=-6;i<=6;i++){const x=i*2.45,z=34+(1-Math.pow(i/7,2))*9.5;it.push({t:'ell',c:[x,366,z],r:[1.5,2.6,1.3]});}
    return it;
  };
  /* ----- 아래턱뼈: U자형 몸통 + 가지 + 턱관절 돌기 + 치아 ----- */
  CUSTOM.mandible=()=>{
    const it=[];
    for(const s of [1,-1]){
      it.push({t:'tube',pts:[[s*26,394,-4],[s*26,376,-3],[s*24,358,2],[s*21,350,10],[s*14,347,24],[s*6,346,32]],r:3.1});   // 가지→몸통
      it.push({t:'ell',c:[s*26,395,-4],r:[3.8,3.2,3.8]});          // 턱관절 돌기
      it.push({t:'cap',a:[s*25,384,6,s*24,371,10],r:1.8});          // 근돌기(앞쪽 돌기)
    }
    it.push({t:'ell',c:[0,347,33],r:[6.5,3.6,3.2]});              // 턱끝(이융기)
    for(let i=-5;i<=5;i++){const x=i*2.35,z=33+(1-Math.pow(i/6,2))*5.2;it.push({t:'ell',c:[x,356.5,z],r:[1.4,2.4,1.2]});}  // 아래 치아
    return it;
  };
  /* ----- 척추 가로돌기 ----- */
  const prevE={cspine:EXTRA.cspine,tspine:EXTRA.tspine,lspine:EXTRA.lspine};
  const tp=(arr,n,y0,dy,w0,dw,len,r)=>{
    for(let k=0;k<n;k++){const y=y0+k*dy,z=zS(y),w=w0+k*dw;
      for(const s of [1,-1])arr.push({t:'cap',a:[s*w*.34,470-y,z-w*.12,s*(w*.34+len),470-y+1,z-w*.22-3],r});}
    return arr;
  };
  EXTRA.cspine=sg=>tp(prevE.cspine(sg),7,114,8.4,20,0,9,1.7);
  EXTRA.tspine=sg=>tp(prevE.tspine(sg),12,170,10.8,24,.75,17,2);
  EXTRA.lspine=sg=>tp(prevE.lspine(sg),5,302,18,36,.6,16,3);
})();
