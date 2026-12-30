// Exhaust the two distinct double splits at degree 11 and the four-column
// comparison at degree 12. Each thread handles one ordered pair of ratios.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CU(x) do {cudaError_t err=(x); if(err!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(err));std::exit(1);}}while(0)
__device__ int weight(int a,int b,int c,int d,int p) {
 int pairs=((a+b)%p==0)+((a+c)%p==0)+((a+d)%p==0);
 return 1-pairs;
}
__device__ int five(int a,int b,int c,int d,int e,int p) {
 int v[5]={a,b,c,d,e},out=1;
 for(int i=0;i<5;i++) for(int j=0;j<i;j++) out-=((v[i]+v[j])%p==0);
 return out;
}
__global__ void pairs(int p,int *out) {
 unsigned int id=blockIdx.x*blockDim.x+threadIdx.x;
 unsigned int n=p-2;
 if(id>=n*n*n*n) return;
 int r=2+id%n; id/=n;
 int t=2+id%n; id/=n;
 int a=1+id%n; int b=1+id/n;
 int x[3]={1,a,p-1-a},y[3]={1,b,p-1-b};
 int local[3]={0,0,0};
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){
  int u=x[i]*y[j]%p,A=u*r%p,B=u+p-A;
  for(int l=3*i+j+1;l<9;l++){
   int k=l/3,h=l%3,v=x[k]*y[h]%p,C=v*t%p,D=v+p-C;
   int row=(i==k)?five(A,B,C,D,x[i]*y[3-j-h],p):
    weight(A,B,x[i]*y[(j+1)%3],x[i]*y[(j+2)%3],p)*weight(C,D,x[k]*y[(h+1)%3],x[k]*y[(h+2)%3],p);
   int col=(j==h)?five(A,B,C,D,x[3-i-k]*y[j],p):
    weight(A,B,y[j]*x[(i+1)%3],y[j]*x[(i+2)%3],p)*weight(C,D,y[h]*x[(k+1)%3],y[h]*x[(k+2)%3],p);
   local[i==k?0:(j==h?1:2)]+=row*col;
  }
 }
 for(int j=0;j<3;j++)atomicAdd(out+3*b+j,local[j]);
}
__global__ void four(int p,int *out) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int c=i%p,d=(i/p)%p,v=i/(p*p);
 if(v<=0 || v>=p || c<2 || d<2 || c==d) return;
 int a[2]={1,(p-1)/2};
 for(int j=0;j<2;j++) {
  int w=(3*p-1-a[j]-v)%p;
  if(w && (a[j]+v*c+w*d)%p==0)atomicAdd(out+j,weight(1,a[j],v,w,p));
 }
}
int main(){
 int runtime,driver;cudaDeviceProp dev;
 CU(cudaGetDeviceProperties(&dev,0)); CU(cudaRuntimeGetVersion(&runtime));CU(cudaDriverGetVersion(&driver));
 std::printf("device=%s runtime=%d driver=%d backend=cuda fallback=false threads=128\n",dev.name,runtime,driver);
 int *out,arr[3*128];CU(cudaMalloc(&out,sizeof arr));
 cudaEvent_t start,stop;CU(cudaEventCreate(&start));CU(cudaEventCreate(&stop));
 int primes[]={5,7,11,13,17,19,23,29,31,37,43,53,61,73,83,97};
 for(int p:primes){
  CU(cudaMemset(out,0,sizeof arr));int n=p-2;
  CU(cudaEventRecord(start));
  pairs<<<(n*n*n*n+127)/128,128>>>(p,out); CU(cudaGetLastError());
  four<<<(p*p*p+127)/128,128>>>(p,out); CU(cudaGetLastError());
  CU(cudaEventRecord(stop)); CU(cudaEventSynchronize(stop));float ms;CU(cudaEventElapsedTime(&ms,start,stop));
  CU(cudaMemcpy(arr,out,sizeof arr,cudaMemcpyDeviceToHost));
  int base=2147483647,ap=0,eq=0;
  for(int b=1;b<p-1;b++){
   int s=arr[3*b]+arr[3*b+1]+arr[3*b+2];
   if(s<base)base=s;
   if(b==1)ap=s;
   if((1+b+b*b)%p==0)eq=s;
  }
  for(int b=1;b<p-1;b++) {
   int s=arr[3*b]+arr[3*b+1]+arr[3*b+2];
   int want=(b==1||b==p-2||2*b==p-1)?96:((1+b+b*b)%p==0?72:0);
   if(s!=ap-96+want)return 2;
  }
  if(arr[0]+2!=arr[1])return 3;
  std::printf("%d %d %d %d %d %d %d %.3f\n",p,n*n*n*n,base,ap,eq,arr[0],arr[1],ms);
 }
 CU(cudaFree(out));return 0;
}
