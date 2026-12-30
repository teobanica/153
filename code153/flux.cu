// Dual incidence counts for the two defects at order 25.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CK(a) do {cudaError_t e=(a); if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(2);}}while(0)
__global__ void sweep(unsigned *hist){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=1953125)return;
 int u[9],c[25],w=0;
 for(int j=0;j<9;j++){u[j]=id%5;id/=5;}
 for(int x=0;x<5;x++)for(int y=0;y<5;y++){
  int v=0;
  for(int j=2;j>=0;j--)v=v*x+u[3*j]+y*(u[3*j+1]+y*u[3*j+2]);
  c[5*x+y]=v%5;w+=(v%5!=0);
 }
 int a=0,b=0;
 if(w>=9)for(int m=1;m<5;m++)for(int t=0;t<5;t++){
  bool sym=true;
  for(int i=1;i<5;i++)for(int j=0;j<i;j++)
   if(c[5*i+(m*j+t)%5]!=c[5*j+(m*i+t)%5])sym=false;
  b+=sym;
  if(w!=15 || !sym)continue;
  for(int step=1;step<=2;step++){
   int z=3*c[t]%5;
   if(!z)continue;
   bool valid=true;
   for(int i=0;i<5;i++)for(int j=0;j<5;j++){
    int d=(j+5-i)%5;
    int expected=d==0?2*z:((d==step || d==5-step)?5-z:0);
    if(c[5*i+(m*j+t)%5]!=expected%5)valid=false;
   }
   a+=valid;
  }
 }
 atomicAdd(hist+((w*21+b)*41+a),1u);
}
int main(){
 cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));
 printf("GPU %s\n",prop.name);
 const int K=26*21*41;
 unsigned *d,*h=new unsigned[K];
 CK(cudaMalloc(&d,K*sizeof(unsigned)));CK(cudaMemset(d,0,K*sizeof(unsigned)));
 sweep<<<(1953125+127)/128,128>>>(d);CK(cudaGetLastError());
 CK(cudaMemcpy(h,d,K*sizeof(unsigned),cudaMemcpyDeviceToHost));CK(cudaFree(d));
 puts("weight symmetric graph count");
 for(int i=0;i<K;i++)if(h[i])printf("%d %d %d %u\n",i/861,i/41%21,i%41,h[i]);
 delete[]h;
}
