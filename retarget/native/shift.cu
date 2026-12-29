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
__constant__ Joint chain[2][7];
struct Frame {V hu,hf,hx,hz,ex; T q[7],mode;};
D void add(T H[7][7],T *b,V *j,V e,T w,int start){
 for(int a=start;a<7;a++){
  b[a]+=w*j[a].dot(e);
  for(int c=start;c<=a;c++) H[a][c]+=w*j[a].dot(j[c]);
 }
}
#ifdef __CUDACC__
__global__ void solve(Frame *f,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
#else
static void solve(Frame *f,int n,int i){
#endif
 if(i>=n)return;
 Frame &t=f[i]; if(!t.mode)return;
 int start=t.mode==1?4:0;
 Joint *m=chain[i%2]; T q[7];
 for(int a=0;a<7;a++)q[a]=t.q[a];
 V hy=t.hz.cross(t.hx);
 for(int iter=0;iter<9;iter++){
  R r={{1,0,0},{0,1,0},{0,0,1}}; V p={},pos[7],ax[7],ex;
  for(int a=0;a<7;a++){
   pos[a]=p=p+r*m[a].p;r=r*m[a].r; ax[a]=r*m[a].ax;
   T s,c;sincos(q[a],&s,&c);
   if(a==0||a==3||a==5)r=r*R{{c,0,-s},{0,1,0},{s,0,c}};
   else if(a==1||a==4)r=r*R{{1,0,0},{0,c,s},{0,-s,c}};
   else r=r*R{{c,s,0},{-s,c,0},{0,0,1}};
   if(a==3)ex=r.x;
  }
  V u=(pos[3]-pos[1]).unit(),v=(pos[6]-pos[3]).unit();
  T fl=(pos[6]-pos[3]).len();
  T H[7][7]={},b[7]={}; V j[7],du[7],dv[7];
  for(int a=start;a<7;a++){
   du[a]=a<3?ax[a].cross(u):V{};
   V d=a<4?ax[a].cross(v):ax[a].cross(pos[6]-pos[a])*(1/fl);
   dv[a]=d-v*v.dot(d);
   j[a]=du[a]+dv[a];
  }
  add(H,b,j,t.hu+t.hf-u-v,24,start);
  if(!start){
   add(H,b,du,t.hu-u,1.8,start);add(H,b,dv,t.hf-v,1.8,start);
  }
  for(int a=start;a<7;a++)j[a]=ax[a].cross(r.x);
  add(H,b,j,t.hx-r.x,3.,start);
  for(int a=start;a<7;a++)j[a]=ax[a].cross(r.z);
  add(H,b,j,t.hz-r.z,1.2,start);
  for(int a=start;a<7;a++)j[a]=ax[a].cross(r.y);
  add(H,b,j,hy-r.y,.15,start);
  for(int a=start;a<7;a++)j[a]=ax[a].cross(a<4?r.x-ex:r.x);
  add(H,b,j,t.hx-t.ex-r.x+ex,2.4,start);
  for(int a=start;a<7;a++){
   T reg=a<4?.055:.027;
   H[a][a]+=reg+.055;b[a]+=reg*(t.q[a]-q[a]);
   if((q[a]<=m[a].lo+.011&&b[a]<0)||(q[a]>=m[a].hi-.011&&b[a]>0))
     H[a][a]+=1e4;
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
