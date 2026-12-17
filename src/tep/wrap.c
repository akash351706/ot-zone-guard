/* Closed-loop Tennessee Eastman process with explicit conduits between control zones.
   The process model (tefunc, teinit and helpers) is included unchanged from camaramm/tennessee-eastman-challenge (see scripts/build_tep.sh).
   The control loops follow the published decentralised scheme (temain_mod.f, Russell, Chiang and Braatz), written again in C.
   A conduit carries a set point from the computer or operator of one zone to a controller in another zone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "teprob.h"
#include "core.inc"
#define NC 10
/* set points: 0 A feed, 1 D feed, 2 E feed, 3 total feed, 4 purge, 5 stripper temperature, 6 reactor temperature, 7 reactor level, 8 separator level, 9 stripper level */
typedef struct {
  char pv[sizeof(pv_)], dv[sizeof(dvec_)], rs[sizeof(randsd_)], co[sizeof(const_)], te[sizeof(teproc_)], wl[sizeof(wlk_)];
  double yy[50], yp[50], t; long step; int down, flag;
  double send[NC], sp9, sp10, err[24], u[12];
} Sim;
static void in(Sim *s){memcpy(&pv_,s->pv,sizeof pv_);memcpy(&dvec_,s->dv,sizeof dvec_);memcpy(&randsd_,s->rs,sizeof randsd_);memcpy(&const_,s->co,sizeof const_);memcpy(&teproc_,s->te,sizeof teproc_);memcpy(&wlk_,s->wl,sizeof wlk_);}
static void out(Sim *s){memcpy(s->pv,&pv_,sizeof pv_);memcpy(s->dv,&dvec_,sizeof dvec_);memcpy(s->rs,&randsd_,sizeof randsd_);memcpy(s->co,&const_,sizeof const_);memcpy(s->te,&teproc_,sizeof teproc_);memcpy(s->wl,&wlk_,sizeof wlk_);}
static const double SP0[NC]={.25052,3664.,4509.3,9.3477,.33712,65.731,120.40,75.,50.,50.}, XM0[12]={63.053,53.980,24.644,61.302,22.210,40.064,38.100,46.534,47.446,41.106,18.114,50.};
int sim_size(void){return (int)sizeof(Sim);}
void sim_init(Sim *s,double seed){
  memset(s,0,sizeof *s); memset(&dvec_,0,sizeof dvec_); const integer n=50; teinit(&n,&s->t,s->yy,s->yp); randsd_.g=seed; dvec_.idv[20]=0;
  memcpy(s->send,SP0,sizeof SP0); s->sp9=230.31; s->sp10=94.599; for(int i=0;i<12;i++){pv_.xmv[i]=XM0[i]; s->u[i]=XM0[i];} out(s);
}
#define P(i,g,sp,y,span) {double e=((sp)-(y))*100./(span); d=(g)*(e-E[i]); E[i]=e;}
#define PI(i,g,ti,h,sp,y,span) {double e=((sp)-(y))*100./(span); d=(g)*((e-E[i])+e*(h)/(ti)); E[i]=e;}
/* r: set points as the receiving controllers get them; cmd: offsets added to the valve commands; bias: offsets on the 41 measurements used by the controllers; idv: disturbances; oper: the four set points chosen by operators */
void sim_run(Sim *s,int nsec,const double *r,const double *cmd,const double *bias,const int *idv,const double *oper){
  const integer n=50; const double H=1./3600.; in(s); for(int i=0;i<20;i++) dvec_.idv[i]=idv[i];
  double *E=s->err,*U=s->u,d; for(int i=0;i<4;i++) s->send[6+i]=oper[i];
  for(int k=0;k<nsec&&!s->down;k++){ long I=++s->step; double X[42]; for(int i=0;i<41;i++) X[i+1]=pv_.xmeas[i]+bias[i];
    if(I%3==0){
      P(1,1.,r[1],X[2],5811.) U[0]+=d; P(2,1.,r[2],X[3],8354.) U[1]+=d; P(3,1.,r[0],X[1],1.017) U[2]+=d; P(4,1.,r[3],X[4],15.25) U[3]+=d;
      PI(5,-.083,1./3600.,3*H,26.902,X[5],53.) U[4]+=d;
      if(X[13]>=2950.){U[5]=100.; s->flag=1;} else if(s->flag==1&&X[13]>=2633.7) U[5]=100.; else if(s->flag==1){U[5]=40.06; s->send[4]=.33712; E[6]=0; s->flag=0;}
      else if(X[13]<=2300.){U[5]=0.; s->flag=2;} else if(s->flag==2&&X[13]<=2633.7) U[5]=0.; else if(s->flag==2){U[5]=40.06; s->send[4]=.33712; E[6]=0; s->flag=0;}
      else {P(6,1.22,r[4],X[10],1.) U[5]+=d;}
      P(7,-2.06,r[8],X[12],70.) U[6]+=d; P(8,-1.62,r[9],X[15],70.) U[7]+=d; P(9,.41,s->sp9,X[19],460.) U[8]+=d;
      PI(10,-1.56,1452./3600.,3*H,s->sp10,X[21],150.) U[9]+=d; PI(11,1.09,2600./3600.,3*H,22.949,X[17],46.) U[10]+=d;
      PI(16,.169,236./3600.,3*H,r[5],X[18],130.) s->sp9+=d*4.6; PI(17,1.11,3168./3600.,3*H,r[7],X[8],50.) s->send[3]+=d*.1525; PI(18,28.3,982./3600.,3*H,r[6],X[9],150.) s->sp10+=d*1.5;
    }
    if(I%360==0){
      PI(13,18.,3168./3600.,360*H,32.188,X[23],100.) s->send[0]+=d*.01017; PI(14,8.3,3168./3600.,360*H,6.8820,X[26],100.) s->send[1]+=d*58.11;
      PI(15,2.37,5069./3600.,360*H,18.776,X[27],100.) s->send[2]+=d*83.54; PI(19,-83.2/15.,6336./3600.,360*H,13.823,X[30],26.) s->send[4]+=d*.01; }
    if(I%900==0){PI(20,-16.3/5.,12408./3600.,900*H,.83570,X[38],1.6) s->send[5]+=d*1.3;}
    for(int i=0;i<11;i++){if(U[i]<0)U[i]=0; if(U[i]>100)U[i]=100; double v=U[i]+cmd[i]; pv_.xmv[i]=v<0?0:v>100?100:v;}
    for(int i=0;i<50;i++) s->yy[i]+=s->yp[i]*H; s->t+=H; tefunc(&n,&s->t,s->yy,s->yp);
    if(dvec_.idv[20]) s->down=(int)dvec_.idv[20]; }
  out(s);
}
/* z: 41 measurements, 12 valve positions, 10 sent set points, liquid volumes of reactor, separator, stripper (m3), reactor pressure (kPa gauge), reactor temperature, shutdown code */
void sim_read(Sim *s,double *z){in(s); for(int i=0;i<41;i++) z[i]=pv_.xmeas[i]; for(int i=0;i<12;i++) z[41+i]=pv_.xmv[i]; memcpy(z+53,s->send,sizeof s->send);
  z[63]=teproc_.vlr/35.3145; z[64]=teproc_.vls/35.3145; z[65]=teproc_.vlc/35.3145; z[66]=(teproc_.ptr-760.)/760.*101.325; z[67]=teproc_.tcr; z[68]=s->down;}
/* the receiving gateway reports the value it accepted, and the sending controller continues from there (external reset, the usual remedy against wind-up in cascades) */
void sim_track(Sim *s,const double *v,const int *w){for(int i=0;i<6;i++) if(w[i]) s->send[i]=v[i];}
