// Full transform for the level-five moment certificate. Compile with nvcc -O3 -std=c++17.
#include <cuda_runtime.h>
#include <array>
#include <vector>
#include <map>
#include <fstream>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#define OK(x) do{auto rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(rc));exit(2);}}while(0)
constexpr int N=1953125, P=65521, K=6, B=128;
__constant__ int root[5];
__global__ void step(int* a,int stride){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=N/5*K)return;
 int x=(j/stride)*5*stride+j%stride;
 int v[5];
 for(int i=0;i<5;++i)v[i]=a[x+i*stride];
 for(int i=0;i<5;++i){
  long long z=0;
  for(int h=0;h<5;++h)z+=1LL*root[i*h%5]*v[h];
  a[x+i*stride]=z%P;
 }
}
__global__ void defects(unsigned char *out){
 int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=N)return;
 int d[9],n=id,q[25];
 for(int k=8;k>=0;k--){d[k]=n%5;n/=5;}
 for(int a=0;a<5;a++)for(int b=0;b<5;b++){
  int x=0;
  for(int r=2;r>=0;r--)x=x*a+(d[3*r+2]*b+d[3*r+1])*b+d[3*r];
  q[5*a+b]=x*a*a*b*b%5;
 }
 int count=65,rat=65;
 for(int r=1;r<=4;r++)for(int c=0;c<5;c++){
  int t[5][5],v[5];
  for(int i=0;i<5;i++)for(int j=0;j<5;j++)t[i][j]=q[5*i+(c+j*r)%5];
  int ok=1;
  for(int i=0;i<5;i++)v[i]=t[0][0]+t[i][i]-t[0][i]-t[i][0];
  int inv[5]={0,1,3,2,4};
  for(int i=1;i<5;i++)for(int j=i+1;j<5;j++)
   if((t[i][i]+t[j][j]-t[i][j]-t[j][i]-(j-i)*(v[j]*inv[j]-v[i]*inv[i]))%5)ok=0;
  rat+=4*ok;
  for(int s=1;s<5;s++){
   int sum=0;
   for(int i=0;i<5;i++){int j=(i+s)%5;sum+=t[i][i]+t[j][j]-t[i][j]-t[j][i];}
   count+=(sum%5==0);
  }
 }
 out[2*id]=count;out[2*id+1]=rat;
}
using Key=std::array<int,K>;
int main(){
 std::ifstream f("spectra.txt");
 int id,lines=0;
 std::vector<int> x(N*K),seen(N,-1);
 while(f>>id){
  int z[9],co[K];
  for(int j=0;j<9;j++){z[j]=id%5;id/=5;}
  for(int &v:co)if(!(f>>v))return 3;
  for(int a=1;a<5;a++)for(int b=0;b<5;b++)for(int c=1;c<5;c++)for(int d=0;d<5;d++){
   int A[3][3]={{1,b,b*b},{0,a,2*a*b},{0,0,a*a}};
   int C[3][3]={{1,d,d*d},{0,c,2*c*d},{0,0,c*c}};
   int y[9]={};
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int u=i;u<3;u++)for(int v=j;v<3;v++)
     y[i*3+j]+=A[i][u]*C[j][v]*z[3*u+v];
   for(int s=1;s<5;s++)for(int tr=0;tr<2;tr++){
    int idx=0;
    for(int j=8;j>=0;j--)idx=5*idx+(s*y[tr?3*(j%3)+j/3:j])%5;
    if(seen[idx]>=0 && seen[idx]!=lines)return 4;
    seen[idx]=lines;
    for(int j=0;j<K;j++)x[N*j+idx]=co[j];
   }
  }
  lines++;
 }
 printf("spectra=%d frequencies=%d\n",lines,int(N-std::count(seen.begin(),seen.end(),-1)));
 if(lines!=52)return 5;
 int roots[5]={1};
 for(int i=1;i<5;i++)roots[i]=int(21009LL*roots[i-1]%P);
 if(21009LL*roots[4]%P!=1)return 6;
 cudaDeviceProp prop{};OK(cudaGetDeviceProperties(&prop,0));int rt,dr;
 OK(cudaRuntimeGetVersion(&rt));OK(cudaDriverGetVersion(&dr));
 OK(cudaMemcpyToSymbol(root,roots,sizeof(roots)));
 int *a;unsigned char *d;
 OK(cudaMalloc(&a,N*K*sizeof(int)));OK(cudaMalloc(&d,2*N));
 OK(cudaMemcpy(a,x.data(),N*K*sizeof(int),cudaMemcpyHostToDevice));
 cudaEvent_t b,e;OK(cudaEventCreate(&b));OK(cudaEventCreate(&e));OK(cudaEventRecord(b));
 for(int h=1;h<N;h*=5){step<<<(N/5*K+B-1)/B,B>>>(a,h);OK(cudaGetLastError());}
 defects<<<(N+B-1)/B,B>>>(d);OK(cudaGetLastError());
 OK(cudaEventRecord(e));OK(cudaEventSynchronize(e));float ms;OK(cudaEventElapsedTime(&ms,b,e));
 printf("device=%s runtime=%d driver=%d backend=cuda fallback=false tuples=%d blocksize=%d kernels=10 ms=%.3f\n",prop.name,rt,dr,N,B,ms);
 std::vector<unsigned char> v(2*N);
 OK(cudaMemcpy(x.data(),a,N*K*sizeof(int),cudaMemcpyDeviceToHost));OK(cudaMemcpy(v.data(),d,2*N,cudaMemcpyDeviceToHost));
 OK(cudaFree(a));OK(cudaFree(d));
 int sizes[K]={34,485,764,784,813,816},oc[K]={28,117,15,11,0,0},rc[K]={5,1,0,0,0,0};
 for(int k=0;k<K;k++){
  std::map<Key,std::array<int,4>> classes;
  for(int i=0;i<N;i++){
   Key key{};for(int j=0;j<=k;j++)key[j]=x[N*j+i];
   auto &u=classes[key];
   if(u[0]){u[2]|=u[0]!=v[2*i];u[3]|=u[1]!=v[2*i+1];}
   u[0]=v[2*i];u[1]=v[2*i+1];
  }
  int o=0,r=0;for(auto &pair:classes){o+=pair.second[2];r+=pair.second[3];}
  printf("%d %d %d %d\n",k?11+k:9,int(classes.size()),o,r);
  if(classes.size()!=sizes[k]||o!=oc[k]||r!=rc[k])return 7;
 }
}
