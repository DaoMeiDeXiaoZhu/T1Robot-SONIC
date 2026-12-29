#include "motion.cc"
extern "C" void step(const mjModel*m,int n,const double*q,double*o){
 for(int i=0;i<n;i++,q+=29,o+=109){
  detect(m,q);
  for(int leg=0;leg<2;leg++){
   int id=7+6*leg;
   double *p=d->xpos+3*id,*r=d->xmat+9*id;
   std::copy(p,p+3,o+leg*12);std::copy(r,r+9,o+leg*12+3);
   for(int j=0;j<6;j++){
    int ji=m->body_jntadr[id-5+j];
    double rel[3];mju_sub3(rel,p,d->xanchor+3*ji);
    mju_cross(o+24+leg*36+6*j,d->xaxis+3*ji,rel);
    std::copy(d->xaxis+3*ji,d->xaxis+3*ji+3,o+24+leg*36+6*j+3);
   }
  }
  for(int j=0;j<d->ncon;j++){
   auto &c=d->contact[j];
   int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
   if(std::max(a,b)>=17||-c.dist<=o[96])continue;
   o[96]=-c.dist;std::fill(o+97,o+109,0.);
   for(int side=0;side<2;side++){
    int id=side?b:a;
    for(;id>=2&&id<=13;id=m->body_parentid[id]){
     int idx=m->body_jntadr[id];double rel[3],u[3];
     mju_sub3(rel,c.pos,d->xanchor+3*idx);
     mju_cross(u,d->xaxis+3*idx,rel);
     o[97+id-2]+=(side?1:-1)*mju_dot3(u,c.frame);
    }
   }
  }
 }
}
