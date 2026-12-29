#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cstring>
static mjData *d;
static void detect(const mjModel*m,const double*q){
 if(!d)d=mj_makeData(m);
 std::memcpy(d->qpos+7,q,sizeof(double)*29);
 mj_fwdKinematics(m,d);
 mj_collision(m,d);
}
extern "C" void scan(const mjModel*m,int n,const double*q,double*o){
 for(int i=0;i<n;i++,o+=6,q+=29){
  detect(m,q);
  for(int j=0;j<d->ncon;j++){
   auto &c=d->contact[j];int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
   if(a>b)std::swap(a,b);
   int k=b>=17?0:1;double depth=-1000*c.dist;
   if(depth>o[k]){o[k]=depth;o[k+2]=a*32+b;o[k+4]=c.geom[0]*64+c.geom[1];}
  }
 }
}
