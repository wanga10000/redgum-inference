#include <algorithm>
#include <stdexcept>
#include <hip/hip_runtime.h>
#include "batch.h"
#include "mx_layout.h"
#include <cmath>
namespace ds {
using W=uint32_t;
__device__ __forceinline__ float widen(U x){return __uint_as_float(W(x)<<16);}
__device__ __forceinline__ U narrow(float v){
    W b=__float_as_uint(v);return (b+32767+((b>>16)&1))>>16;
}
__device__ __forceinline__ float half_value(U x){return float(__builtin_bit_cast(_Float16,x));}
__device__ __forceinline__ float sum(float v){
    #pragma unroll
    for(int i=16;i;i/=2)v+=__shfl_xor(v,i,32);
    return v;
}
template<int T> __device__ __forceinline__ float total(float v){
    __shared__ float partial[T/32];
    v=sum(v);
    if((threadIdx.x&31)==0)partial[threadIdx.x>>5]=v;
    __syncthreads();
    v=(threadIdx.x%32<T/32)?partial[threadIdx.x%32]:0;
    v=sum(v);
    __syncthreads();
    return v;
}
// WANGA_FUNC_8. Host dispatch picks the variants that remove this direction
// only after set_refusal() with a nonzero scale.
__constant__ float refusal_r[5120];
__constant__ float refusal_s;
inline bool& refusal_flag(){static bool on=false;return on;}
void set_refusal(const float* r,float s){
    if(hipMemcpyToSymbol(HIP_SYMBOL(refusal_r),r,5120*sizeof(float))!=hipSuccess ||
       hipMemcpyToSymbol(HIP_SYMBOL(refusal_s),&s,sizeof(float))!=hipSuccess)
        throw std::runtime_error("refusal upload");
    refusal_flag()=s!=0.f;
}
bool refusal_enabled(){return refusal_flag();}
__device__ __forceinline__ W bits6(const B* bytes,int i){
    auto p=bytes+3*(i/4);
    return (W(p[0])|(W(p[1])<<8)|(W(p[2])<<16))>>(6*(i%4))&63;
}
#include "stripe.inc"
// A wave owns one output row. Keep each lane's products in K order
// and retain the separate Q5 offset and Q6 signed scales.
template<int bits> __device__ __forceinline__ float dot(Quant w,const U* x,int r){
    if constexpr(bits!=8)if(w.striped)return striped_dot<bits>(w,x,r);
    const int lane=threadIdx.x&31;
    float acc=0;
    if constexpr(bits==8){
        for(int t=lane*32;t<w.width;t+=1024){
            int off=r*w.width+t;
            float d=half_value(w.base[off/32]);
            #pragma unroll
            for(int i=0;i<32;i++){
                float coef=d*float((int8_t)w.q[off+i]);
                acc+=widen(x[t+i])*coef;
            }
        }
    }else{
        for(int t=(lane/8)*256;t<w.width;t+=1024){
            int block=r*w.width+t;
            float d=half_value(w.base[block/256]);
            float dm=0;
            if constexpr(bits==5)dm=half_value(w.bias[block/256]);
            #pragma unroll
            for(int group=0;group<4;group++){
                int k=128*((lane%8)/4)+32*group+8*(lane%4);
                int start=block+k;
                const B* p=w.q+(start/8)*bits;
                float scale,shift;
                if constexpr(bits==6){
                    scale=d*float((int8_t)w.sc[start/16]);shift=0;
                }else{
                    scale=d*bits6(w.sc,start/32);
                    shift=dm*bits6(w.mn,start/32);
                }
                W first=W(p[0])|(W(p[1])<<8)|(W(p[2])<<16);
                W second;
                if constexpr(bits==6)second=W(p[3])|(W(p[4])<<8)|(W(p[5])<<16);
                else second=(W(p[2])>>4)|(W(p[3])<<4)|(W(p[4])<<12);
                #pragma unroll
                for(int j=0;j<8;j++){
                    W word=j<4?first:second;
                    int code=int((word>>((j&3)*bits))&((1<<bits)-1));
                    if constexpr(bits==6)code=(code^32)-32;
                    float coef=scale*float(code)-shift;
                    acc+=coef*widen(x[t+k+j]);
                }
            }
        }
    }
    return sum(acc);
}
#include "native_projection.inc"
template<int bits,class T> __global__ void gemv(Quant m,const U* x,T* out){
    int row=blockIdx.x*4+(threadIdx.x>>5);
    if(row>=m.rows)return;
    float v=dot<bits>(m,x,row);
    if((threadIdx.x&31)==0){
        if constexpr(sizeof(T)==2)out[row]=narrow(v);
        else out[row]=v;
    }
}
template<class T> static void project(Quant w,const U* x,T* y,Stream s){
    auto grid=(w.rows+3)/4;
    if(w.bits==mx8)gemv<mx8,T><<<grid,128,0,s>>>(w,x,y);
    else if(w.bits==bf16_head)gemv<bf16_head,T><<<grid,128,0,s>>>(w,x,y);
    else if(w.bits==bf16_matrix)gemv<bf16_matrix,T><<<grid,128,0,s>>>(w,x,y);
    else if(w.bits==5)gemv<5,T><<<grid,128,0,s>>>(w,x,y);
    else if(w.bits==6)gemv<6,T><<<grid,128,0,s>>>(w,x,y);
    else gemv<8,T><<<grid,128,0,s>>>(w,x,y);
}
void linear(Quant w,const U* x,U* y,Stream s){project(w,x,y,s);}
void linear_f32(Quant w,const U* x,float* y,Stream s){project(w,x,y,s);}
#include "packed_dense.inc"
__global__ void init_state(State* a){
    int i=blockIdx.x*256+threadIdx.x;
    #pragma unroll
    for(int t=0;t<4;t++)a->h[t][i]=a->x[i];
    if(i<4)a->pre[i]=i==0?1.f:0.f;
}
void begin(State* a,Stream s){init_state<<<20,256,0,s>>>(a);}
template<int N> __global__ void rms(U* x,const float* w){
    x+=blockIdx.x*N;
    float sq=0;
    for(int i=threadIdx.x;i<N;i+=256){float v=widen(x[i]);sq+=v*v;}
    float inv=1.f/sqrtf(total<256>(sq)/float(N)+1e-20f);
    for(int i=threadIdx.x;i<N;i+=256)x[i]=narrow(widen(x[i])*inv*w[i]);
}
template<class FrameT> __global__ void collapse(FrameT* a,U* x){
    a+=blockIdx.y;x+=blockIdx.y*5120;
    int i=blockIdx.x*256+threadIdx.x;
    float v=0;
    #pragma unroll
    for(int j=0;j<4;j++)v+=a->pre[j]*widen(a->h[j][i]);
    x[i]=narrow(v);
}
template<class FrameT> __global__ void mixing(FrameT* a,Link link){
    a+=blockIdx.y;
    int r=blockIdx.x;
    float v=0;
    auto input=(const U*)a->h;
    for(int j=threadIdx.x;j<20480;j+=256){
        float z=widen(input[j]);
        v+=z*(r==24?z:link.fn[r*20480+j]);
    }
    float q=total<256>(v);
    if(!threadIdx.x){
        if(r==24)a->raw[0]=1.f/sqrtf(q/20480.f+1e-20f);
        else a->meta[r]=q;
    }
}
__device__ inline float sigmoid(float z){return 1.f/(1.f+expf(-z));}

// Preserve the original 80 products per lane and the two-stage sum tree.
// A 32-thread group writes one wave's partial directly for balance().
template<int N,int T> __global__ void link_projection(State* a,Link link){
    int r=blockIdx.x/(256/T),t=threadIdx.x+T*(blockIdx.x%(256/T));
    float v=0;
    const auto input=(const U*)a->h;
    #pragma unroll N
    for(int j=t;j<20480;j+=256){
        float z=widen(input[j]);
        v+=z*(r==24?z:link.fn[r*20480+j]);
    }
    if constexpr(T==32){
        float q=sum(v);
        if(!threadIdx.x)a->raw[8+blockIdx.x]=q;
    }else{
        float q=total<256>(v);
        if(!threadIdx.x){
            if(r==24)a->raw[0]=1.f/sqrtf(q/20480.f+1e-20f);
            else a->meta[r]=q;
        }
    }
}
// All 32 lanes participate. Permute inside each 16-lane half
// because the 4 x 4 values in lanes 0..15 repeat in lanes 16..31.
// Each mask nibble is the source index in its half-wave.
template<bool tile,int delta>
__device__ __forceinline__ float balance_partner(float v){
    static_assert(delta==1 || delta==2 || delta==4 || delta==8);
    if constexpr(!tile)return __shfl_xor(v,delta,32);
    int x=__float_as_int(v);
    if constexpr(delta==1)return __int_as_float(__builtin_amdgcn_mov_dpp(x,0xb1,15,15,false));
    if constexpr(delta==2)return __int_as_float(__builtin_amdgcn_mov_dpp(x,0x4e,15,15,false));
    if constexpr(delta==4)return __int_as_float(__builtin_amdgcn_permlane16(0,x,0x32107654,0xba98fedc,1,0));
    return __int_as_float(__builtin_amdgcn_permlane16(0,x,0xfedcba98,0x76543210,1,0));
}
template<bool Split,bool tile=false,class FrameT> __device__ __forceinline__ void balance_lane(FrameT* a,Link link){
    a+=blockIdx.y;
    int i=threadIdx.x;
    float z=0;
    if constexpr(Split){
        const float* p=a->raw+8+8*min(i,24);
        float q=((p[0]+p[4])+(p[2]+p[6]))+((p[1]+p[5])+(p[3]+p[7]));
        float scale=1.f/sqrtf(__shfl(q,24,32)/20480.f+1e-20f);
        if(i<24)z=q*scale*link.sc[min(2,i/4)]+link.bias[i];
    }else if(i<24)z=a->meta[i]*a->raw[0]*link.sc[min(2,i/4)]+link.bias[i];
    if(i<4)a->pre[i]=sigmoid(z)+1e-6f;
    if(i>=4 && i<8)a->post[i-4]=2.f*sigmoid(z);
    // Threads 8..23 own a 4 by 4 matrix. Operate with all 32 lanes
    // participating in shuffles, avoiding any inactive source lane.
    float u=__shfl(z,(i%16)+8,32);
    float m=fmaxf(u,balance_partner<tile,1>(u));
    m=fmaxf(m,balance_partner<tile,2>(m));
    float e=expf(u-m);
    float t=e+balance_partner<tile,1>(e);
    e=e/(t+balance_partner<tile,2>(t))+1e-6f;
    #pragma unroll 4
    for(int step=0;step<20;step++){
        if(step){
            float r=e+balance_partner<tile,1>(e);
            e/=r+balance_partner<tile,2>(r)+1e-6f;
        }
        float c=e+balance_partner<tile,4>(e);
        e/=c+balance_partner<tile,8>(c)+1e-6f;
    }
    if(i<16)a->comb[i]=e;
}
template<bool Split=false,class FrameT> __global__ void balance(FrameT* a,Link link){
    balance_lane<Split>(a,link);
}
// The first 50 workgroups of a 128-thread projection can perform
// all 200 wave reductions while the remaining groups project x.
// The next kernel consumes these partials in the original tree.
template<int Unroll=16,int N=1>
__device__ __forceinline__ void link_waves(State* a,Link link){
    const int wave=blockIdx.x*4+threadIdx.x/32;
    const int row=wave/8;
    float v[N]={};
    #pragma unroll Unroll
    for(int j=wave%8*32+threadIdx.x%32;j<20480;j+=256){
        // Fetch the link before converting h. On gfx1201 this lets
        // the compiler overlap the two streams of memory requests.
        float coeff=row==24?0.f:link.fn[row*20480+j];
        #pragma unroll
        for(int t=0;t<N;t++){
            float z=widen(reinterpret_cast<const U*>(a[t].h)[j]);
            v[t]+=z*(row==24?z:coeff);
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float q=sum(v[t]);
        if(!(threadIdx.x&31))a[t].raw[8+wave]=q;
    }
}
template<class FrameT> __device__ __forceinline__ void residual_body(FrameT* a,const U* peer,const U* partial){
    int k=blockIdx.x*256+threadIdx.x;
    float y=widen(narrow(widen(partial[k])+widen(peer[k])));
    float h[4];
    #pragma unroll
    for(int i=0;i<4;i++)h[i]=widen(a->h[i][k]);
    #pragma unroll
    for(int j=0;j<4;j++){
        float v=0;
        #pragma unroll
        for(int i=0;i<4;i++)v+=a->comb[i*4+j]*h[i];
        a->h[j][k]=narrow(v+a->post[j]*y);
    }
}
template<class FrameT> __global__ void residual(FrameT* a,const U* peer,const U* partial){
    residual_body(a+blockIdx.y,peer+blockIdx.y*5120,partial+blockIdx.y*5120);
}
// One 1024-lane workgroup per row: project the joined output off the
// refusal direction, then apply the same stream update as residual_body.
template<class FrameT> __device__ __forceinline__ void residual_ref_body(FrameT* a,const U* peer,const U* partial){
    float d=0;
    for(int k=threadIdx.x;k<5120;k+=1024)d+=refusal_r[k]*widen(narrow(widen(partial[k])+widen(peer[k])));
    d=total<1024>(d)*refusal_s;
    for(int k=threadIdx.x;k<5120;k+=1024){
        float y=widen(narrow(widen(partial[k])+widen(peer[k])))-d*refusal_r[k];
        float h[4];
        #pragma unroll
        for(int i=0;i<4;i++)h[i]=widen(a->h[i][k]);
        #pragma unroll
        for(int j=0;j<4;j++){
            float v=0;
            #pragma unroll
            for(int i=0;i<4;i++)v+=a->comb[i*4+j]*h[i];
            a->h[j][k]=narrow(v+a->post[j]*y);
        }
    }
}
template<class FrameT> __global__ __launch_bounds__(1024) void residual_ref(FrameT* a,const U* peer,const U* partial){
    residual_ref_body(a+blockIdx.y,peer+blockIdx.y*5120,partial+blockIdx.y*5120);
}
template<class FrameT> inline void residual_launch(FrameT* a,const U* peer,const U* partial,int n,Stream s,bool main=true){
    if(main && refusal_flag())residual_ref<<<dim3(1,n),1024,0,s>>>(a,peer,partial);
    else residual<<<dim3(20,n),256,0,s>>>(a,peer,partial);
}
// Reuse the same 256-lane sum tree and the original BF16 rounding
// point. The normalized input only needs the previous sublayer's gates.
__device__ __forceinline__ void collapse_norm_body(State* a,U* out,const float* norm){
    float row[20],sq=0;
    #pragma unroll
    for(int j=0;j<20;j++){
        int k=threadIdx.x+j*256;
        float v=0;
        #pragma unroll
        for(int i=0;i<4;i++)v+=a->pre[i]*widen(a->h[i][k]);
        float x=widen(narrow(v));
        row[j]=x;sq+=x*x;
    }
    float inv=1.f/sqrtf(total<256>(sq)/5120.f+1e-20f);
    #pragma unroll
    for(int j=0;j<20;j++){
        int k=threadIdx.x+j*256;
        out[k]=narrow(row[j]*inv*norm[k]);
    }
}
__global__ void collapse_norm(State* a,U* out,const float* norm){
    collapse_norm_body(a,out,norm);
}
static void update_link(State* a,Link l,Stream s,int opt){
    switch((opt>>4)&3){
        case 1:link_projection<16,256><<<25,256,0,s>>>(a,l);break;
        case 2:link_projection<80,256><<<25,256,0,s>>>(a,l);break;
        case 3:
            link_projection<16,32><<<200,32,0,s>>>(a,l);
            balance<true><<<1,32,0,s>>>(a,l);
            return;
        default:mixing<<<25,256,0,s>>>(a,l);
    }
    balance<<<1,32,0,s>>>(a,l);
}
static void connect(State* a,Link l,U* x,Stream s,int opt){
    if(opt&8)collapse_norm<<<1,256,0,s>>>(a,x,l.norm);
    else{
        collapse<<<20,256,0,s>>>(a,x);
        rms<5120><<<1,256,0,s>>>(x,l.norm);
    }
    if(!(opt&4))update_link(a,l,s,opt);
}
template<class FrameT,bool R=false> __global__ void engram_update(FrameT* a,const float* gate,const U* kvtable){
    a+=blockIdx.y;kvtable+=blockIdx.y*25600;
    int j=blockIdx.x;
    float sx=0,sk=0,prod=0;
    for(int i=threadIdx.x;i<5120;i+=256){
        float h=widen(a->h[j][i]),k=widen(kvtable[j*5120+i]);
        sx+=h*h;sk+=k*k;prod+=h*gate[j*5120+i]*k;
    }
    float dx=total<256>(sx),dk=total<256>(sk),v=total<256>(prod);
    v/=sqrtf(dx/5120.f+1e-20f)*sqrtf(dk/5120.f+1e-20f)*sqrtf(5120.f);
    float g=sigmoid(copysignf(sqrtf(fmaxf(1e-6f,fabsf(v))),v));
    if constexpr(R){
        float dv=0;
        for(int i=threadIdx.x;i<5120;i+=256)dv+=refusal_r[i]*widen(kvtable[20480+i]);
        dv=total<256>(dv)*refusal_s;
        for(int i=threadIdx.x;i<5120;i+=256)
            a->h[j][i]=narrow(widen(a->h[j][i])+g*(widen(kvtable[20480+i])-dv*refusal_r[i]));
    }else{
        for(int i=threadIdx.x;i<5120;i+=256)a->h[j][i]=narrow(widen(a->h[j][i])+g*widen(kvtable[20480+i]));
    }
}
template<class FrameT> inline void engram_launch(FrameT* a,const float* gate,const U* kvtable,int n,Stream s){
    if(refusal_flag())engram_update<FrameT,true><<<dim3(4,n),256,0,s>>>(a,gate,kvtable);
    else engram_update<<<dim3(4,n),256,0,s>>>(a,gate,kvtable);
}
__device__ inline float load_router(float value){return value;}
__device__ inline float load_router(U value){return widen(value);}
template<int N,class T> __global__ void router(const U* x,float* score,const T* w){
    x+=blockIdx.y*5120;score+=blockIdx.y*384;
    int e=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    float v=0;
    #pragma unroll N
    for(int i=lane;i<5120;i+=32)v=fmaf(load_router(w[5120*e+i]),widen(x[i]),v);
    v=sum(v);
    if(!lane)score[e]=v;
}
// For a long prompt reuse each FP32 router weight across four
// activations, retaining every FMA and the wave reduction order.
template<class T> __global__ void router4(const U* x,float* score,const T* w,int count){
    const int e=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    int row=4*blockIdx.y;
    float values[4]{};
    #pragma unroll 4
    for(int i=lane;i<5120;i+=32){
        float weight=load_router(w[5120*e+i]);
        #pragma unroll
        for(int j=0;j<4;j++)if(row+j<count)
            values[j]=fmaf(weight,widen(x[5120*(row+j)+i]),values[j]);
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        float v=sum(values[j]);
        if(!lane && row+j<count)score[384*(row+j)+e]=v;
    }
}
template<bool fast> __device__ __forceinline__ void choose_body(const float* score,Selection* route,const float* bias,const U* x,Post* mapped){
    __shared__ float vals[384],ranks[384];
    __shared__ int selected[6];
    int i=threadIdx.x;
    float z=score[i],v=sqrtf(z>20.f?z:log1pf(expf(z)));
    float key=v+bias[i];
    vals[i]=v;ranks[i]=key;
    __syncthreads();
    int better=0;
    if constexpr(fast){
        // The first six lanes by score within each wave contain
        // every possible overall winner. Keep the original expert
        // index for deterministic ties in both passes.
        __shared__ int candidate[72];
        __shared__ float value[72];
        const int base=(i/32)*32;
        #pragma unroll
        for(int j=0;j<32;j++){
            float other=ranks[base+j];
            better+=(other>key || (other==key && base+j<i));
        }
        if(better<6){
            int at=i/32*6+better;
            candidate[at]=i;value[at]=key;
        }
        __syncthreads();
        if(i<72){
            int id=candidate[i];
            float q=value[i];
            int rank=0;
            #pragma unroll 12
            for(int j=0;j<72;j++)
                rank+=value[j]>q || (value[j]==q && candidate[j]<id);
            if(rank<6)selected[rank]=id;
        }
    }else{
        #pragma unroll 16
        for(int k=0;k<384;k++)better+=(ranks[k]>key || (ranks[k]==key && k<i));
        if(better<6)selected[better]=i;
    }
    __syncthreads();
    if(mapped){
        for(int j=i;j<5120;j+=384)mapped->x[j]=x[j];
    }
    if(i<6){
        float den=0;
        for(int k=0;k<6;k++)den+=vals[selected[k]];
        route->id[i]=selected[i];
        route->weights[i]=vals[selected[i]]*(1.5f/(den+1e-20f));
        if(mapped){
            mapped->route.id[i]=selected[i];
            mapped->route.weights[i]=route->weights[i];
        }
    }
}
template<bool fast> __global__ void choose(const float* score,Selection* route,const float* bias,const U* x,Post* mapped){
    choose_body<fast>(score+blockIdx.x*384,route+blockIdx.x,bias,x,mapped);
}
void route_kernel(const U* x,float* score,Selection* route,int n,const float* router_w,
                  const float* bias,Post* mapped,int opt,Stream s,const U* compact,int kind){
    if(kind){
        if(opt&2)router4<<<dim3(96,(n+3)/4),128,0,s>>>(x,score,compact,n);
        else if(kind==1)router<4><<<dim3(96,n),128,0,s>>>(x,score,compact);
        else if(kind==2)router<16><<<dim3(96,n),128,0,s>>>(x,score,compact);
        else router<32><<<dim3(96,n),128,0,s>>>(x,score,compact);
    }else if(opt&2)router4<<<dim3(96,(n+3)/4),128,0,s>>>(x,score,router_w,n);
    else router<4><<<dim3(96,n),128,0,s>>>(x,score,router_w);
    if(opt&1)choose<true><<<n,384,0,s>>>(score,route,bias,x,mapped);
    else choose<false><<<n,384,0,s>>>(score,route,bias,x,mapped);
}
#include "residual_norm.inc"
void select_experts(State* a,const Layer& l,const U* peer,Stream s,Post* mapped,int opt){
    if((opt&12)==12 && (opt&768)){
        switch((opt>>8)&3){
        case 1:if(refusal_flag())residual_norm<256,true><<<1,256,0,s>>>(a,peer,l.ffn.norm);
                else residual_norm<256><<<1,256,0,s>>>(a,peer,l.ffn.norm);break;
        case 2:if(refusal_flag())residual_norm<512,true><<<1,512,0,s>>>(a,peer,l.ffn.norm);
                else residual_norm<512><<<1,512,0,s>>>(a,peer,l.ffn.norm);break;
        case 3:if(refusal_flag())residual_norm<1024,true><<<1,1024,0,s>>>(a,peer,l.ffn.norm);
                else residual_norm<1024><<<1,1024,0,s>>>(a,peer,l.ffn.norm);break;
        }
    }else{
        residual_launch(a,peer,a->a,1,s);
        connect(a,l.ffn,a->work.x,s,opt);
    }
    route_kernel(a->work.x,a->score,&a->work.route,1,l.router,l.correction,mapped,opt,s,l.router_bf,l.router_mode);
}
__global__ void silu(State* a,int width,const float* table){
    int i=blockIdx.x*256+threadIdx.x;
    a->inner[i]=narrow(table[a->gated[i]]*fminf(10.f,fmaxf(-10.f,widen(a->gated[i+width]))));
}
template<int bits> __global__ void shared_mix(State* a,Quant w,Link link){
    if(blockIdx.x<50){link_waves(a,link);return;}
    int row=(blockIdx.x-50)*4+threadIdx.x/32;
    float val=dot<bits>(w,a->work.x,row);
    if(!(threadIdx.x&31))a->gated[row]=narrow(val);
}
__global__ void silu_mix(State* a,int width,const float* table,Link link){
    if(!blockIdx.x){
        if(threadIdx.x<32)balance_lane<true>(a,link);
        return;
    }
    int i=(blockIdx.x-1)*256+threadIdx.x;
    a->inner[i]=narrow(table[a->gated[i]]*fminf(10.f,fmaxf(-10.f,widen(a->gated[i+width]))));
}
void shared_expert(State* a,const Layer& l,const float* table,Stream s,int opt){
    // No expert reads the new gates until the residual is formed.
    // Issue these kernels after publishing the activation to the host.
    if((opt&132)==132){
        int groups=l.gu.rows/4+50;
        if(l.gu.bits==mx8)shared_mix<mx8><<<groups,128,0,s>>>(a,l.gu,l.ffn);
        else if(l.gu.bits==6)shared_mix<6><<<groups,128,0,s>>>(a,l.gu,l.ffn);
        else if(l.gu.bits==8)shared_mix<8><<<groups,128,0,s>>>(a,l.gu,l.ffn);
        else shared_mix<5><<<groups,128,0,s>>>(a,l.gu,l.ffn);
        silu_mix<<<l.shared_width/256+1,256,0,s>>>(a,l.shared_width,table,l.ffn);
    }else{
        if(opt&4)update_link(a,l.ffn,s,opt);
        linear(l.gu,a->work.x,a->gated,s);
        silu<<<l.shared_width/256,256,0,s>>>(a,l.shared_width,table);
    }
    linear(l.down,a->inner,a->shared,s);
}
__device__ __forceinline__ void gather_body(State* a,int mapping,const U* cold){
    int k=blockIdx.x*256+threadIdx.x;
    float v=0.f;
    #pragma unroll
    for(int i=0;i<6;i++){
        int n=(mapping>>(i*4))&15;
        U y=n>=8?a->gpu[n-8][k]:cold[n*5120+k];
        v=fmaf(a->work.route.weights[i],widen(y),v);
    }
    a->ffn[k]=narrow(widen(narrow(v))+widen(a->shared[k]));
}
__global__ void gather(State* a,int mapping,const U* cold){
    gather_body(a,mapping,cold);
}
void combine(State* a,int mapping,Stream s,const U* mapped){gather<<<20,256,0,s>>>(a,mapping,mapped?mapped:a->all[0]);}
void finish_experts(State* a,const U* peer,Stream s,bool main){residual_launch(a,peer,a->ffn,1,s,main);}
void head(State* a,const float* weight,Quant w,Stream s){
    collapse<<<20,256,0,s>>>(a,a->x);
    rms<5120><<<1,256,0,s>>>(a->x,weight);
    linear_f32(w,a->x,a->logits,s);
}
}
namespace ds {
#include "attention.inc"
}


namespace ds {
#include "prompt_tiles.inc"
#include "batch.inc"
}

// DSpark uses the mean of four incoming residual streams at layers 37..39.
// Hold tentative inputs in a separate array until main-model acceptance.
namespace ds {
template<class T> __global__ void store_mean(U* rows,const T* h,int slice,int start){
    int k=threadIdx.x+blockIdx.x*256,t=blockIdx.y;
    float x=0;
    for(int j=0;j<4;j++)x+=widen(h[t].h[j][k]);
    rows[(((start+t)&127)*3+slice)*5120+k]=narrow(x*.25f);
}
void capture_mean(U* rows,const State* h,int slice,int start,int n,Stream s){
    store_mean<<<dim3(20,n),256,0,s>>>(rows,h,slice,start);
}
void capture_prompt_mean(U* rows,Prompt p,int slice,Stream s){
    int skip=std::max(0,p.n-128);
    store_mean<<<dim3(20,p.n-skip),256,0,s>>>(rows,p.f+skip,slice,p.start+skip);
}
__global__ void copy_means(U* ring,const U* trial,int start){
    int k=threadIdx.x+blockIdx.x*256,t=blockIdx.y;
    ring[((start+t)&127)*15360+k]=trial[t*15360+k];
}
void publish_mean(U* ring,const U* trial,int start,int n,Stream s){
    copy_means<<<dim3(60,n),256,0,s>>>(ring,trial,start);
}
}
