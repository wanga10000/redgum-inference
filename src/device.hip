#include <hip/hip_runtime.h>
#include "device.h"
#include "mx_layout.h"
#include <cstdio>
#include <stdexcept>
namespace {
constexpr int D=5120,F=1152, matrix=mx::Active::matrix, unit=mx::Active::unit;
void checked(hipError_t rc,int line){
    if(rc!=hipSuccess){
        fprintf(stderr,"HIP line %d %s\n",line,hipGetErrorString(rc));
        throw std::runtime_error("HIP operation failed");
    }
}
#define GPU(x) checked((x),__LINE__)
using byte=uint8_t;
using word=uint32_t;
using bf16=uint16_t;
__device__ inline float fp(bf16 a){return __uint_as_float(word(a)<<16);}
__device__ inline bf16 rounded(float a){
    word v=__float_as_uint(a);return (v+32767+((v>>16)&1))>>16;
}
__global__ void make_lut(float* table){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float g=fminf(fp(bf16(i)),10.f);
    table[i]=g/(1.f+expf(-g));
}
__device__ inline float coeff(word e){
    return __uint_as_float(e>=2?(e-1)<<23:0x200000u<<e);
}
// Each lane owns one 32-value block, preserving the checkpoint's
// accumulation order. For the transposed CPU layout, each group of
// four lanes needs one byte from each of four consecutive words.
template<int V> __device__ inline word codes(const byte* p,int lane){
    if constexpr(V==0){
        const byte* base=p+(lane&~3)*4+(lane&3);
        return word(base[0])|(word(base[4])<<8)|(word(base[8])<<16)|(word(base[12])<<24);
    }else{
        word a=((const word*)p)[lane];
        // Exchange index bit 0 between lane and byte, then bit 1.
        word b=__shfl_xor(a,1,32);
        word t=(lane&1)?__builtin_amdgcn_perm(a,b,0x07030501u):__builtin_amdgcn_perm(b,a,0x06020400u);
        word z=__shfl_xor(t,2,32);
        return (lane&2)?__builtin_amdgcn_perm(t,z,0x07060302u):__builtin_amdgcn_perm(z,t,0x05040100u);
    }
}
template<bool packed>
__device__ inline float scale_value(const byte* tile,int lane,int n){
    if(packed && n==32)return coeff(112+((tile[lane&15]>>(lane>=16?4:0))&15));
    return coeff(tile[lane]);
}
template<int K,int V,bool packed=mx::packed>
__device__ inline float product(const byte* __restrict__ w,const bf16* __restrict__ x,int lane){
    float val=0;
    #pragma unroll 1
    for(int b=lane;b<K/32;b+=32){
        int n=(K==1152 && b>=32)?4:32;
        const byte* tile=w+(b/32)*mx::Layout<packed>::tile;
        float scale=scale_value<packed>(tile,lane,n);
        int offset=packed && n==32?16:n;
        word bits[4];
        #pragma unroll
        for(int g=0;g<4;g++)bits[g]=codes<V>(tile+offset+n*(4*g),lane);
        #pragma unroll
        for(int g=0;g<4;g++){
            #pragma unroll
            for(int t=0;t<2;t++){
                word idx=bits[g]>>(t*4);
                word mag=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,idx&0x07070707u);
                word signs=mag|((idx&0x08080808u)<<4);
                #pragma unroll
                for(int c=0;c<4;c++){
                    auto raw=bf16(((signs>>(8*c))&255)<<8);
                    float q=float(__builtin_bit_cast(_Float16,raw));
                    val=fmaf(scale*q,fp(x[b*32+g*8+t*4+c]),val);
                }
            }
        }
    }
    #pragma unroll
    for(int step=16;step;step>>=1)val+=__shfl_xor(val,step,32);
    return val;
}
template<int V> __global__ void gu(Batch jobs,const bf16* x,const float* lut,bf16* inner){
    int lane=threadIdx.x%32;
    int r=blockIdx.x*8+threadIdx.x/32;
    int e=blockIdx.y;
    const byte* w=jobs.slots[e]+r*mx::Active::gate;
    auto g=rounded(product<D,V>(w,x,lane));
    auto u=rounded(product<D,V>(w+matrix,x,lane));
    if(!lane)inner[e*F+r]=rounded(lut[g]*fminf(10.f,fmaxf(-10.f,fp(u))));
}
template<int V> __global__ void projection(Batch jobs,const bf16* inner,bf16* y){
    int lane=threadIdx.x%32;
    int r=blockIdx.x*8+threadIdx.x/32;
    int e=blockIdx.y;
    const byte* w=jobs.slots[e]+2*matrix+r*mx::Active::down;
    auto out=rounded(product<F,V>(w,inner+e*F,lane));
    if(!lane)y[e*D+r]=out;
}
}
struct GpuTeam {
    int id,capacity;
    hipStream_t stream{};
    byte* weights{};
    float* lut{};
    bf16 *x{},*inner{},*out{};
    Batch jobs{};
    ~GpuTeam(){
        if(hipSetDevice(id)!=hipSuccess)return;
        if(stream)(void)hipStreamSynchronize(stream);
        if(x)(void)hipFree(x);
        if(lut)(void)hipFree(lut);
        if(stream)(void)hipStreamDestroy(stream);
    }
};
GpuTeam* create_team(int device,int capacity,float* lut,byte* weights){
    if(capacity<6 || capacity>4000)throw std::invalid_argument("capacity");
    GPU(hipSetDevice(device));
    hipDeviceProp_t props{};
    GPU(hipGetDeviceProperties(&props,device));
    if(props.warpSize!=32)throw std::runtime_error("wave32 required");
    auto p=new GpuTeam{device,capacity};
    try{
        GPU(hipStreamCreateWithFlags(&p->stream,hipStreamNonBlocking));
        p->weights=weights;
        GPU(hipMalloc(&p->x,(D+6*F+6*D)*2));
        p->inner=p->x+D;p->out=p->inner+6*F;
        GPU(hipMalloc(&p->lut,65536*4));
        make_lut<<<256,256,0,p->stream>>>(p->lut);
        GPU(hipMemcpyAsync(lut,p->lut,65536*4,hipMemcpyDeviceToHost,p->stream));
        GPU(hipStreamSynchronize(p->stream));
    }catch(...){delete p;throw;}
    return p;
}
void upload_expert(GpuTeam* p,int slot,const byte* w){
    if(slot<0 || slot>=p->capacity)throw std::invalid_argument("expert slot");
    GPU(hipSetDevice(p->id));
    GPU(hipMemcpy(p->weights+size_t(slot)*unit,w,unit,hipMemcpyHostToDevice));
}
static void issue(GpuTeam* p,int variant){
    dim3 a(F/8,p->jobs.count),b(D/8,p->jobs.count);
    if(!variant){
        gu<0><<<a,256,0,p->stream>>>(p->jobs,p->x,p->lut,p->inner);
        projection<0><<<b,256,0,p->stream>>>(p->jobs,p->inner,p->out);
    }else{
        gu<1><<<a,256,0,p->stream>>>(p->jobs,p->x,p->lut,p->inner);
        projection<1><<<b,256,0,p->stream>>>(p->jobs,p->inner,p->out);
    }
    GPU(hipGetLastError());
}
void submit_experts(GpuTeam* p,const int* slots,int n,const bf16* x,int variant){
    if(n<1 || n>6 || unsigned(variant)>1)throw std::invalid_argument("job count or variant");
    GPU(hipSetDevice(p->id));
    p->jobs.count=n;
    for(int i=0;i<n;i++){
        if(slots[i]<0 || slots[i]>=p->capacity)throw std::invalid_argument("slot id");
        p->jobs.slots[i]=p->weights+size_t(slots[i])*unit;
    }
    GPU(hipMemcpyAsync(p->x,x,2*D,hipMemcpyHostToDevice,p->stream));
    issue(p,variant);
}
void collect_experts(GpuTeam* p,bf16* act,bf16* output){
    GPU(hipSetDevice(p->id));
    if(act)GPU(hipMemcpyAsync(act,p->inner,p->jobs.count*F*2,hipMemcpyDeviceToHost,p->stream));
    GPU(hipMemcpyAsync(output,p->out,p->jobs.count*D*2,hipMemcpyDeviceToHost,p->stream));
    GPU(hipStreamSynchronize(p->stream));
}
void free_team(GpuTeam* p){delete p;}
float bench_experts(GpuTeam* p,int n,int variant,int iters){
    if(n<1 || n>6 || iters<1 || p->capacity<24)throw std::invalid_argument("timing");
    GPU(hipSetDevice(p->id));
    hipEvent_t start,end;
    GPU(hipEventCreate(&start));GPU(hipEventCreate(&end));
    p->jobs.count=n;
    for(int i=-12;i<iters;i++){
        if(i==0)GPU(hipEventRecord(start,p->stream));
        for(int j=0;j<n;j++)p->jobs.slots[j]=p->weights+size_t(((i+12)*n+j)%24)*unit;
        issue(p,variant);
    }
    GPU(hipEventRecord(end,p->stream));
    GPU(hipEventSynchronize(end));
    float ms;GPU(hipEventElapsedTime(&ms,start,end));
    GPU(hipEventDestroy(start));GPU(hipEventDestroy(end));
    return ms*1000/iters;
}
const float* device_lut(GpuTeam* p){return p->lut;}
void hot_experts(GpuTeam* p,const int* slots,int n,const bf16* x,bf16* y,void* queue){
    if(n<1 || n>6)throw std::invalid_argument("expert count");
    Batch batch{};
    batch.count=n;
    for(int i=0;i<n;i++){
        if(slots[i]<0 || slots[i]>=p->capacity)throw std::invalid_argument("resident slot");
        batch.slots[i]=p->weights+size_t(slots[i])*unit;
    }
    auto s=static_cast<hipStream_t>(queue);
    gu<0><<<dim3(F/8,n),256,0,s>>>(batch,x,p->lut,p->inner);
    projection<0><<<dim3(D/8,n),256,0,s>>>(batch,p->inner,y);
}
const byte* resident_slot(GpuTeam* p,int slot){
    if(slot<0 || slot>=p->capacity)throw std::out_of_range("resident slot");
    return p->weights+size_t(slot)*unit;
}
