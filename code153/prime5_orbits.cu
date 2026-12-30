#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);}}while(0)
constexpr int N=1953125;
__constant__ int P[225];
__global__ void scan(unsigned char *out){
 int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=N)return;
 int d[9],q[25],x=id;
 for(int j=0;j<9;j++){d[j]=x%5;x/=5;}
 for(int i=0;i<25;i++){int v=0;for(int j=0;j<9;j++)v+=d[j]*P[9*i+j];q[i]=v%5;}
 int ans=65;
 for(int r=1;r<5;r++)for(int t=1;t<5;t++)for(int c=0;c<5;c++){
 int i=0,b=c,z=0;for(int k=0;k<5;k++){int ni=(i-r+5)%5,nb=(b+t)%5;z+=q[5*i+b]+q[5*ni+nb]-q[5*ni+b]-q[5*i+nb];i=ni;b=nb;}
 if(z%5==0)ans++;}
 out[id]=(unsigned char)ans;
}
int pw(int x,int d){int a=1;for(int j=0;j<d;j++)a=a*x%5;return a;}
int main(){cudaDeviceProp pr{};CK(cudaGetDeviceProperties(&pr,0));int rt,dr;CK(cudaRuntimeGetVersion(&rt));CK(cudaDriverGetVersion(&dr));
 int p[225];for(int i=0;i<5;i++)for(int b=0;b<5;b++)for(int a=2;a<5;a++)for(int d=2;d<5;d++)p[9*(5*i+b)+3*(a-2)+(d-2)]=pw(i,a)*pw(b,d)%5;
 CK(cudaMemcpyToSymbol(P,p,sizeof(p)));unsigned char *out;CK(cudaMalloc(&out,N));cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));CK(cudaEventRecord(a));scan<<<(N+127)/128,128>>>(out);
 CK(cudaGetLastError());CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));
 std::vector<unsigned char> h(N);CK(cudaMemcpy(h.data(),out,N,cudaMemcpyDeviceToHost));CK(cudaFree(out));int hist[146]={};for(auto v:h){if(v<65||v>145)return 2;hist[v]++;}
 printf("device=%s runtime=%d driver=%d backend=cuda fallback=false tuples=%d blocks=%d blocksize=128 kernel_ms=%.3f\n",pr.name,rt,dr,N,(N+127)/128,ms);for(int i=65;i<=145;i++)if(hist[i])printf("%d %d\n",i,hist[i]);}
