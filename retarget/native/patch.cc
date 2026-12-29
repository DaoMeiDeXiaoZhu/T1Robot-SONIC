#include "motion.cc"
#include <vector>
using std::max;using std::min;
static double wf=1;
static bool calc(const mjModel*m,const double*q,double*delta,double margin){
 detect(m,q);
 if(!d->ncon)return false;
 struct Row{double g[14],inv,b;};
 Row r[96];int cnt=0;
 for(int j=0;j<d->ncon&&cnt<96;j++){
  auto &c=d->contact[j];
  int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
  if(max(a,b)<17||c.dist>=-0.00012)continue;
  Row&h=r[cnt];std::fill(h.g,h.g+14,0.);
  for(int side=0;side<2;side++){
   int id=side?b:a;
   for(;id>=17;id=m->body_parentid[id]){
    int k=id-17;double rel[3],u[3];int idx=m->body_jntadr[id];
    mju_sub3(rel,c.pos,d->xanchor+3*idx);
    mju_cross(u,d->xaxis+3*idx,rel);
    h.g[k]+=(side?1:-1)*mju_dot3(u,c.frame);
   }
  }
  double len=0;for(int k=0;k<14;k++)len+=h.g[k]*h.g[k]*(k%7>=4?wf:1);
  if(len<.00004)continue;
  h.inv=1/(len+.0004);
  h.b=min(.088,margin-c.dist);
  cnt++;
 }
 if(!cnt)return false;
 for(int it=0;it<3;it++)for(int j=0;j<cnt;j++){
  Row&h=r[j];double s=h.b;
  for(int k=0;k<14;k++)s-=delta[k]*h.g[k];
  if(s<=0)continue;
  for(int k=0;k<14;k++)delta[k]+=s*h.inv*h.g[k]*(k%7>=4?wf:1);
 }
 double n=0;for(int k=0;k<14;k++)n=max(n,fabs(delta[k]));
 if(n>.22)for(int k=0;k<14;k++)delta[k]*=.22/n;
 return true;
}
static void limit(const mjModel*m,int n,double*q,const double*ref,double v,double a){
 for(int it=0;it<55;it++){
  double worst=0;
  for(int i=0;i<n;i++){
   for(int j=15;j<29;j++){
    int p=i*29+j;
    if(i>=1){
     double w=q[p]-q[p-29]; double h=w-std::clamp(w,-v,v);
     if(h){q[p]-=.54*h;q[p-29]+=.54*h;worst=max(worst,fabs(h));}
    }
    if(i>=2){
     double w=q[p]-2*q[p-29]+q[p-58];double h=w-std::clamp(w,-a,a);
     if(h){q[p]-=.18*h;q[p-29]+=.36*h;q[p-58]-=.18*h;worst=max(worst,fabs(h));}
    }
   }
  }
  for(int i=0;i<n;i++)for(int j=15;j<29;j++){
   int p=i*29+j;double cap=(j-15)%7<4?.38:.42;
   double lo=max(ref[p]-cap,m->jnt_range[2*(j+1)]+.0001);
   double hi=min(ref[p]+cap,m->jnt_range[2*(j+1)+1]-.0001);
   q[p]=std::clamp(q[p],lo,hi);
  }
  if(worst<1e-6)break;
 }
}
extern "C" void correct(const mjModel*m,int n,double*q,const double*ref,const float*before,int loops,double sigma,double margin,double v,double a,double w){
 wf=w;
 std::vector<double> z(n*14),weight(n),ker(n*2+1);
 std::vector<int> active(n);
 for(int i=0;i<n;i++)active[i]=before[i*6]>.12;
 int radius=min(n-1,(int)ceil(3*sigma));for(int i=-radius;i<=radius;i++)ker[n+i]=exp(-.5*i*i/(sigma*sigma));
 limit(m,n,q,ref,v,a);
 for(int it=0;it<loops;it++){
  std::fill(z.begin(),z.end(),0.);
  std::fill(weight.begin(),weight.end(),0.);
  bool any=false;
  for(int i=0;i<n;i++){
   if(it>0&&it!=2&&!active[i])continue; if(!active[i]&&!memcmp(q+29*i+15,ref+29*i+15,14*sizeof(double)))continue;
   double dq[14]={};
   if(!calc(m,q+29*i,dq,margin)){active[i]=0;continue;} active[i]=1;
   any=true;
   for(int l=max(i-radius,0);l<=min(n-1,i+radius);l++){
    double w=ker[l-i+n];weight[l]+=w;
    for(int k=0;k<14;k++)z[l*14+k]+=w*dq[k];
   }
  }
  if(!any)break;
  for(int i=0;i<n;i++){
   if(weight[i]==0)continue;
   // Diffuse short corrections to both sides in time.
   double f=(it==0?1.09:.96)/max(weight[i],sigma*1.25);
   for(int k=0;k<14;k++)q[i*29+15+k]+=z[i*14+k]*f;
  }
  limit(m,n,q,ref,v,a);
 }
}
