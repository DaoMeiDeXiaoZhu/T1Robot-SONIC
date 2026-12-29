#include "motion.cc"
#include <vector>
using namespace std;
struct Row{ double g[14],dist; };
static bool project(const mjModel*m,const double*q,const double*t,double*delta,double margin,double rw,double thr){
 detect(m,q);
 Row r[80]={};int n=0;
 for(int side=0;side<2;side++){
  if(t[side*7+6]<.001)continue;
  int sh=18+7*side,e=sh+2,w=sh+5;
  double *a=d->xpos+sh*3,*b=d->xpos+e*3,*c=d->xpos+w*3;
  double u[3],v[3],hu[3],hv[3],dif[3];
  mju_sub3(u,b,a);mju_sub3(v,c,b);
  mju_mulMatVec3(hu,d->xmat+16*9,t+7*side);
  mju_mulMatVec3(hv,d->xmat+16*9,t+7*side+3);
  double l=mju_norm3(u),f=mju_norm3(v);
  for(int k=0;k<3;k++)dif[k]=hu[k]*l+hv[k]*f-u[k]-v[k];
  double err=mju_normalize3(dif);
  if(err>thr){
   Row &row=r[n++];row.dist=(err-thr)*min(1.,t[side*7+6]*3);
   for(int k=0;k<6;k++){
    int idx=m->body_jntadr[sh-1+k];double rel[3],z[3];
    mju_sub3(rel,c,(k==0?a:d->xanchor+3*idx));
    mju_cross(z,d->xaxis+3*idx,rel);
    if(k>=4)mju_addToScl3(z,hv,-mju_dot3(v,z)/f);
    row.g[7*side+k]=mju_dot3(z,dif);
   }
  }
 }
 int nr=n;
 for(int j=0;j<d->ncon&&n<80;j++){
  auto &c=d->contact[j];int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
  if(max(a,b)<17||c.dist>=-.00009)continue;
  Row&row=r[n++];row.dist=margin-c.dist;
  for(int side=0;side<2;side++)for(int id=side?b:a;id>=17;id=m->body_parentid[id]){
    int k=id-17;double rel[3],u[3];int idx=m->body_jntadr[id];
    mju_sub3(rel,c.pos,d->xanchor+3*idx);mju_cross(u,d->xaxis+3*idx,rel);
    row.g[k]+=(side?1:-1)*mju_dot3(u,c.frame);
  }
 }
 if(!n)return false;
 for(int it=0;it<6;it++)for(int j=0;j<n;j++){
  auto &row=r[j];double s=row.dist,len=.00035;
  for(int k=0;k<14;k++){
   s-=row.g[k]*delta[k];
   double step=row.g[k];
   if((step>0&&q[15+k]+delta[k]>.999*m->jnt_range[2*(16+k)+1])||(step<0&&q[15+k]+delta[k]<.999*m->jnt_range[2*(16+k)]))continue;
   len+=step*step*(k%7>=4?rw:1.);
  }
  if(s<=0||len<.00045)continue;
  for(int k=0;k<14;k++)
   delta[k]=clamp(delta[k]+row.g[k]*s/len*(k%7>=4?rw:1.),m->jnt_range[2*(16+k)]+.0005-q[15+k],m->jnt_range[2*(16+k)+1]-.0005-q[15+k]);
 }
 double cap=0;for(int k=0;k<14;k++)cap=max(cap,abs(delta[k]));
 if(cap>.235)for(int k=0;k<14;k++)delta[k]*=.235/cap;
 return true;
}
extern "C" void optimize(const mjModel*m,int n,double*q,const double*base,const double*t,int loops,double sigma,double rw,double thr){
 vector<double> dz(n*14),weight(n);vector<int> active(2*n-1,1);
 for(int it=0;it<loops;it++){
  fill(dz.begin(),dz.end(),0.);fill(weight.begin(),weight.end(),0.);
  bool any=false;
  double bw=max(1.18,sigma-.28*it);
  for(int i=0;i<2*n-1;i++){
   if(!(it==0||it==2||it==loops-2||active[i]))continue;
   double dq[14]={},v[29];int h=i/2;
   if(i%2)for(int j=0;j<29;j++)v[j]=.5*(q[29*h+j]+q[29*h+29+j]);
   bool changed=project(m,i%2?v:q+29*h,t+14*i,dq,.0045,rw,thr);
   active[i]=changed;
   if(!changed)continue;
   any=true;
   for(int a=max(0,h-8);a<=min(h+8,n-1);a++){
    double p=(a-.5*i)/bw,wt=exp(-.5*p*p);
    weight[a]+=wt;
    for(int j=0;j<14;j++)dz[14*a+j]+=dq[j]*wt;
   }
  }
  if(!any)break;
  for(int a=0;a<n;a++)for(int j=0;j<14;j++){
   int k=29*a+15+j;
   double cap=(j%7<4?.46:.55);
   q[k]=clamp(q[k]+1.08*dz[a*14+j]/max(1.22*bw,weight[a]),max(base[k]-cap,m->jnt_range[2*(16+j)]+.0005),min(base[k]+cap,m->jnt_range[2*(16+j)+1]-.0005));
  }
 }
}
