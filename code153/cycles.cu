// nvcc -O3 -std=c++17 -arch=sm_86 cycles.cu -o cycles
// Independent modular verification of the examples. No floating point.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do {cudaError_t s=(x); if(s!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(s));std::exit(1);}} while(0)

__device__ int add2(int x,int y,int p,int sign){
    return ((x/p+p+sign*(y/p))%p)*p+(x%p+p+sign*(y%p))%p;
}
__device__ int dot(int x,int y,int p){
    return (x/p)*(y/p)+(x%p)*(y%p);
}
__device__ int table(int n,int i,int b){
    if(n==72){
        if(!i)return 0;
        int t=b;
        for(int j=1;j<i;j++)t*=9;
        return t;
    }
    if(n==81)return dot(i,i,3)*dot(b,b,3);
    return (i/5)*(i/5)*(b/5!=0)+(i%5)*(i%5)*(b%5!=0);
}
__global__ void cycles(int n,int *totals){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*n)return;
    int p=n==625?5:3;
    int m=p*p, v=id%n, r=(id/n)/m, t=(id/n)%m;
    int i=v/m,b=v%m,e=0;
    // Each orbit is counted at its unique least vertex.
    do{
        int j=n==72?(i^r):add2(i,r,p,-1), c=add2(b,t,p,1);
        e+=table(n,i,b)+table(n,j,c)-table(n,i,c)-table(n,j,b);
        i=j;b=c;
        if(i*m+b<v)return;
    }while(i*m+b!=v);
    int s=n==72?6*4782969:p;
    if(e%s==0)atomicAdd(totals,1);
}
__global__ void rows(int *totals){
    int x=threadIdx.x;
    if(x>=81)return;
    int i=x/9,a=x%9;
    int cnt[2][3]={};
    for(int j=0;j<9;j++)for(int b=0;b<9;b++){
        int e=dot(i,j,3)+dot(a,b,3)+table(81,i,b);
        int l=(j/3)*(j%3)+(1-(j%3)*(j%3))*dot(b,b,3);
        ++cnt[0][(e+l+81)%3];
        ++cnt[1][(e-dot(j,b,3)+81)%3];
    }
    atomicAdd(totals+1,min(cnt[0][0],min(cnt[0][1],cnt[0][2])));
    atomicAdd(totals+2,max(cnt[1][0],max(cnt[1][1],cnt[1][2])));
}
int main(){
    cudaDeviceProp device; CK(cudaGetDeviceProperties(&device,0));
    int runtime; CK(cudaRuntimeGetVersion(&runtime));
    std::printf("backend=cuda fallback=false device=%s runtime=%d threads=128\n",device.name,runtime);
    int *d; CK(cudaMalloc(&d,3*sizeof(int)));
    int orders[]={72,81,625}, expected[]={1188,513,26625};
    for(int h=0;h<3;h++){
        int n=orders[h],out[3];
        CK(cudaMemset(d,0,3*sizeof(int)));
        cycles<<<(n*n+127)/128,128>>>(n,d); CK(cudaGetLastError());
        if(n==81){rows<<<1,128>>>(d);CK(cudaGetLastError());}
        CK(cudaDeviceSynchronize());CK(cudaMemcpy(out,d,sizeof(out),cudaMemcpyDeviceToHost));
        std::printf("order %d defect %d\n",n,out[0]);
        if(n==81)std::printf("order 81 row extrema %d %d\n",out[1],out[2]);
        if(out[0]!=expected[h]||(n==81&&(out[1]!=1701||out[2]!=2673)))return 2;
    }
    CK(cudaFree(d));std::puts("PASS");return 0;
}
