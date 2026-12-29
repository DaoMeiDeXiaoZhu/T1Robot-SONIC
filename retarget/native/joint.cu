#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include <cstring>
#define __constant__ static
#define __device__
#define __forceinline__ inline
#endif
#include <cmath>
#define D __device__ __forceinline__
using T=double;
struct V{ T x,y,z;
 D V operator+(V a) const{return {x+a.x,y+a.y,z+a.z};}
 D V operator-(V a) const{return {x-a.x,y-a.y,z-a.z};}
 D V operator*(T s) const{return {s*x,s*y,s*z};}
 D T dot(V a) const{return x*a.x+y*a.y+z*a.z;}
 D V cross(V a) const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
 D T len() const{return sqrt(dot(*this));}
 D V unit() const{return *this*(1/len());}
};
struct R{V x,y,z;
 D V operator*(V a) const{return x*a.x+y*a.y+z*a.z;}
 D R operator*(R a) const{return {*this*a.x,*this*a.y,*this*a.z};}
};
struct Joint{V p;R r;V ax;T lo,hi;};
__constant__ Joint chain[4][7];

struct Frame {V u,v,x,z,h,k,ank; T q[7],mode;};
D void add(T H[7][7],T *b,V *j,V e,T w,int start){
 for(int a=start;a<7;a++){
  b[a]+=w*j[a].dot(e);
  for(int c=start;c<=a;c++) H[a][c]+=w*j[a].dot(j[c]);
 }
}
D V err(V u,V v){
 T d=fmin(1.,fmax(-1.,u.dot(v)));
 return (v-u*d)*(acos(d)/sqrt(fmax(.0001,1.-d*d)));
}
#ifdef __CUDACC__
__global__ void solve(Frame *f,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
#else
static void solve(Frame *f,int n,int i){
#endif
 if(i>=n)return;
 Frame &t=f[i]; if(t.mode<0)return;
 const bool arm=t.mode>=10;
 int start=0;
 Joint *m=chain[i%2+2*arm]; T q[7];
 for(int a=0;a<7;a++)q[a]=t.q[a];
 if(!arm && t.mode>=2){q[0]=-1.0;q[1]=0;q[2]=0;q[3]=acos(fmax(-1.,fmin(1.,t.u.dot(t.v))));q[4]=-.4;q[5]=0;}
 if(arm && t.mode>10){q[4]=t.mode==11?1.77:-1.77;q[5]=0;q[6]=0;}
 if(arm && t.mode==13){q[0]=-.4;q[1]=i%2?-.3:.3;q[2]=0;q[3]=0;q[4]=0;}
 V hy=t.z.cross(t.x);
 for(int iter=0;iter<(arm||t.mode>=2?19:9);iter++){
  R r={{1,0,0},{0,1,0},{0,0,1}},th; V p={},pos[7],ax[7],ex;
  for(int a=0;a<7;a++){
   pos[a]=p=p+r*m[a].p;r=r*m[a].r; ax[a]=r*m[a].ax;
   T s,c;sincos(q[a],&s,&c);
   if(m[a].ax.y==1)r=r*R{{c,0,-s},{0,1,0},{s,0,c}};
   else if(m[a].ax.x==1)r=r*R{{1,0,0},{0,c,s},{0,-s,c}};
   else r=r*R{{c,s,0},{-s,c,0},{0,0,1}};
   if(a==2)th=r;
   if(a==3)ex=r.x;
  }
  T H[7][7]={},b[7]={}; V j[7],du[7],dv[7];
  V u=(pos[3]-pos[arm?1:0]).unit(),v=(pos[6]-pos[3]).unit();
  T fl=(pos[6]-pos[3]).len();
  for(int a=0;a<7;a++){
   V d=a<3?ax[a].cross(pos[3]-pos[a])*(1/(pos[3]-pos[arm?1:0]).len()):V{};
   if(arm && a==0)d=ax[a].cross(u);
   du[a]=d-u*u.dot(d);
   d=a<4?ax[a].cross(v):ax[a].cross(pos[6]-pos[a])*(1/fl);
   dv[a]=d-v*v.dot(d); j[a]=du[a]+dv[a];
  }
  T stance=t.mode==1||t.mode==3;
  if(arm){
   add(H,b,j,t.u+t.v-u-v,4,0);
   add(H,b,du,err(u,t.u),8,0);add(H,b,dv,err(v,t.v),4,0);
   for(int a=0;a<7;a++)j[a]=ax[a].cross(a<4?r.x-ex:r.x);
   add(H,b,j,t.x-t.h-r.x+ex,1.6,0);
   T cr=fmin(.99999,fmax(-.99999,ex.dot(r.x))),target=acos(fmin(1.,fmax(-1.,t.h.dot(t.x))));
   for(int a=0;a<7;a++)j[a]={a<4?0.:-ex.dot(ax[a].cross(r.x))/sqrt(1-cr*cr),0,0};
   add(H,b,j,V{target-acos(cr),0,0},2,0);
  }else{
   add(H,b,du,err(u,t.u),2.,0);add(H,b,dv,err(v,t.v),2.,0);
   T cr=fmin(.99999,fmax(-.99999,u.dot(v))),target=acos(fmin(1.,fmax(-1.,t.u.dot(t.v))));
   for(int a=0;a<7;a++)j[a]={-(du[a].dot(v)+dv[a].dot(u))/sqrt(1-cr*cr),0,0};
   add(H,b,j,V{target-acos(cr),0,0},2.5,0);
   for(int a=0;a<7;a++)j[a]=a<3?ax[a].cross(th.x):V{};
   add(H,b,j,err(th.x,t.h),1.45,0);
   for(int a=0;a<7;a++)j[a]=a<3?ax[a].cross(th.y):V{};
   add(H,b,j,err(th.y,t.k),1.45,0);
   for(int a=0;a<7;a++)j[a]=a<4?ax[a].cross(pos[6]-pos[a]):V{};
   add(H,b,j,t.ank-pos[6],t.mode>=2?90.:(stance?850.:275.),0);
  }
  for(int a=0;a<7;a++)j[a]=ax[a].cross(r.x);
  add(H,b,j,err(r.x,t.x),arm?1.9:(stance?7.:2.),0);
  for(int a=0;a<7;a++)j[a]=ax[a].cross(r.z);
  add(H,b,j,err(r.z,t.z),arm?1.05:(stance?3.:1.),0);
  for(int a=0;a<7;a++)j[a]=ax[a].cross(r.y);
  add(H,b,j,err(r.y,hy),arm?.8:.8,0);
  for(int a=0;a<7;a++){
   T reg=arm?.025:(t.mode>=2?.04:(a<4?.45:.05));
   H[a][a]+=reg+.075;b[a]+=reg*(t.q[a]-q[a]);
   if((q[a]<=m[a].lo+.011&&b[a]<0)||(q[a]>=m[a].hi-.011&&b[a]>0)) H[a][a]+=1e5;
  }
  // Solve symmetric positive definite normal equations via Cholesky.
  for(int a=start;a<7;a++){
   for(int c=start;c<=a;c++){
    T z=H[a][c];for(int k=start;k<c;k++)z-=H[a][k]*H[c][k];
    H[a][c]=a==c?sqrt(z):z/H[c][c];
   }
   for(int c=start;c<a;c++)b[a]-=H[a][c]*b[c];
   b[a]/=H[a][a];
  }
  for(int a=6;a>=start;a--){
   for(int c=a+1;c<7;c++)b[a]-=H[c][a]*b[c];
   b[a]/=H[a][a];
   q[a]=fmax(m[a].lo+.01,fmin(m[a].hi-.01,q[a]+fmax(-.35,fmin(.35,b[a]))));
  }
 }
 for(int a=start;a<7;a++)t.q[a]=q[a];
}
#ifdef __CUDACC__
#define TRY(x) {auto e=(x);if(e!=cudaSuccess)return cudaGetErrorString(e);}
extern "C" const char *init(int device,Joint *m){
 TRY(cudaSetDevice(device)); TRY(cudaMemcpyToSymbol(chain,m,sizeof(chain)));return nullptr;
}
extern "C" const char *fit(Frame *t,int n){
 static Frame *g=nullptr;static int cap=0;
 if(cap<n){if(g){TRY(cudaFree(g));}cap=n*2;TRY(cudaMalloc(&g,cap*sizeof(Frame)));}
 TRY(cudaMemcpy(g,t,n*sizeof(Frame),cudaMemcpyHostToDevice));
 solve<<<(n+63)/64,64>>>(g,n);
 TRY(cudaGetLastError()); TRY(cudaMemcpy(t,g,n*sizeof(Frame),cudaMemcpyDeviceToHost));return nullptr;
}

#else
extern "C" const char *init(int,Joint *m){
 std::memcpy(chain,m,sizeof(chain));return nullptr;
}
extern "C" const char *fit(Frame *f,int n){
 for(int i=0;i<n;i++) solve(f,n,i);
 return nullptr;
}
#endif
