// Grouped verification kernels, built alongside the exact same single-row
// product implementation. Each output keeps the original wave and tree.
#include "pair.hip"
#include "verify_device.hpp"
#include "wanga.hpp"
namespace verify {
__global__ void gates(Group g,const float* table){
    int i=blockIdx.y;
    int lane=threadIdx.x%32,row=blockIdx.x*8+threadIdx.x/32;
    auto& a=g.state[g.loc[i]/6];
    int e=g.loc[i]%6;
    const byte* w=g.weights[i]+row*mx::Active::gate;
    auto gate=rounded(product<D,0>(w,a.work.x,lane));
    auto up=rounded(product<D,0>(w+matrix,a.work.x,lane));
    if(!lane)a.all[e][row]=rounded(table[gate]*fminf(10.f,fmaxf(-10.f,fp(up))));
}
__global__ void downs(Group g){
    int i=blockIdx.y;
    int lane=threadIdx.x%32,row=blockIdx.x*8+threadIdx.x/32;
    auto& a=g.state[g.loc[i]/6];
    int e=g.loc[i]%6;
    const byte* w=g.weights[i]+2*matrix+row*mx::Active::down;
    auto y=rounded(product<F,0>(w,a.all[e],lane));
    if(!lane)a.gpu[e][row]=y;
}
void issue(Group g,const float* table,ds::Stream s){
    if(!g.count)return;
    gates<<<dim3(F/8,g.count),256,0,s>>>(g,table);
    downs<<<dim3(D/8,g.count),256,0,s>>>(g);
}
template<int bits> __global__ void groups(ds::State* a,ds::OutputGroups weights){
    int row=blockIdx.x*4+threadIdx.x/32,g=blockIdx.y;
    a+=blockIdx.z;
    float v=ds::dot<bits>(weights.w[g],a->qb+g*4096,row);
    if(!(threadIdx.x&31))a->oa[1024*g+row]=ds::narrow(v);
}
template<int bits,bool head> __global__ void project(ds::State* a,ds::Quant w){
    int row=blockIdx.x*4+threadIdx.x/32;
    a+=blockIdx.y;
    if(row>=w.rows)return;
    float v=ds::dot<bits>(w,head?a->x:a->oa,row);
    if(!(threadIdx.x&31)){
        if constexpr(head)a->logits[row]=v;
        else a->a[row]=ds::narrow(v);
    }
}
template<bool final> void rows(ds::State* a,ds::Quant w,int n,ds::Stream s){
    dim3 grid((w.rows+3)/4,n);
    if(w.bits==ds::mx8)project<ds::mx8,final><<<grid,128,0,s>>>(a,w);
    else if(w.bits==ds::bf16_head)project<ds::bf16_head,final><<<grid,128,0,s>>>(a,w);
    else if(w.bits==ds::bf16_matrix)project<ds::bf16_matrix,final><<<grid,128,0,s>>>(a,w);
    else if(w.bits==6)project<6,final><<<grid,128,0,s>>>(a,w);
    else if(w.bits==5)project<5,final><<<grid,128,0,s>>>(a,w);
    else project<8,final><<<grid,128,0,s>>>(a,w);
}
void outputs(ds::State* a,const ds::Layer& l,int n,ds::Stream s){
    int bits=l.oa[0].bits;
    for(int i=1;i<4;i++)if(l.oa[i].bits!=bits)throw std::runtime_error("output group types");
    ds::OutputGroups w{{l.oa[0],l.oa[1],l.oa[2],l.oa[3]}};
    if(bits==ds::mx8)groups<ds::mx8><<<dim3(256,4,n),128,0,s>>>(a,w);
    else if(bits==6)groups<6><<<dim3(256,4,n),128,0,s>>>(a,w);
    else if(bits==5)groups<5><<<dim3(256,4,n),128,0,s>>>(a,w);
    else throw std::runtime_error("unsupported group type");
    rows<false>(a,l.ob,n,s);
}
__global__ void prepare_head(ds::State* a,const float* weight){
    a+=blockIdx.x;
    ds::collapse_norm_body(a,a->x,weight);
}
void head(ds::State* a,const float* weight,ds::Quant w,int n,ds::Stream s){
    prepare_head<<<n,256,0,s>>>(a,weight);
    rows<true>(a,w,n,s);
}
}

namespace verify {
template<bool storing> __global__ void transaction(Undo* buf,Ends dst,int pos,int n,int accept){
    const int l=blockIdx.x,j=threadIdx.x;
    if(l<40){
        const int t=blockIdx.y;
        if(t<accept || t>=n || pos+t<128)return;
        auto p=dst.rings[l]+((pos+t)&127)*512+j;
        auto q=&buf->ring[l][t][j];
        if constexpr(storing)*q=*p;
        else *p=*q;
    }else if constexpr(!storing){
        if(blockIdx.y || !accept || !((pos+accept)&1))return;
        int row=((pos&1)+accept-1)/2;
        auto p=dst.pairs[l-40];auto q=buf->pair[l-40][row];
        p[j]=q[j];p[j+512]=q[j+512];
    }
}
void save(Undo* buf,Ends dst,int pos,int n,ds::Stream s){
    if(pos+n<=128)return;
    transaction<true><<<dim3(40,n),512,0,s>>>(buf,dst,pos,n,0);
}
void commit(Undo* buf,Ends dst,int pos,int n,int accept,ds::Stream s){
    if((pos+n<=128 || n==accept) && (!accept || !((pos+accept)&1)))return;
    transaction<false><<<dim3(43,n),512,0,s>>>(buf,dst,pos,n,accept);
}
}

#include "verify_dense.inc"
#include "verify_link.inc"
namespace verify {
// A separate grid dimension handles the input rows. Reuse the single-row
// arithmetic for residuals, routing ties and the six selected assignments.
template<bool ffn> __global__ void join_rows(State* a,const State* b){
    a+=blockIdx.y;b+=blockIdx.y;
    ds::residual_body(a,ffn?b->ffn:b->a,ffn?a->ffn:a->a);
}
template<bool ffn> __global__ __launch_bounds__(1024) void join_rows_ref(State* a,const State* b){
    a+=blockIdx.y;b+=blockIdx.y;
    ds::residual_ref_body(a,ffn?b->ffn:b->a,ffn?a->ffn:a->a);
}
void join(State* a,const State* b,int n,Stream s,bool main){
    if(main && ds::refusal_enabled())join_rows_ref<true><<<dim3(1,n),1024,0,s>>>(a,b);
    else join_rows<true><<<dim3(20,n),256,0,s>>>(a,b);
}
__global__ void normalize_router(State* a,const float* norm){
    a+=blockIdx.x;
    ds::collapse_norm_body(a,a->work.x,norm);
}
template<class T> __global__ void score_rows(State* a,const T* w,int n){
    int id=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    float v[6]={};
    for(int k=lane;k<5120;k+=32){
        float coeff=ds::load_router(w[id*5120+k]);
        #pragma unroll
        for(int t=0;t<6;t++)if(t<n)v[t]=fmaf(coeff,widen(a[t].work.x[k]),v[t]);
    }
    #pragma unroll
    for(int t=0;t<6;t++)if(t<n){
        float val=ds::sum(v[t]);
        if(!lane)a[t].score[id]=val;
    }
}
#include "verify_router.inc"
#include "estimate.inc"

template<bool fast> __global__ void choices(State* a,const float* bias,ds::Post* post){
    a+=blockIdx.x;
    ds::choose_body<fast>(a->score,&a->work.route,bias,a->work.x,post+blockIdx.x);
}
// The first stage reads remote partials with many workgroups in flight.
// Collapse the new residuals immediately but keep the rounded BF16 state.
__global__ void fold_router(State* a,const State* other) {
    const int k=blockIdx.x*128+threadIdx.x;
    a+=blockIdx.y; other+=blockIdx.y;
    const U *p=a->a,*q=other->a;
    float y=widen(narrow(widen(p[k])+widen(q[k])));
    float h[4],sum=0;
    #pragma unroll
    for(int i=0;i<4;i++)h[i]=widen(a->h[i][k]);
    #pragma unroll
    for(int j=0;j<4;j++){
        float v=0;
        #pragma unroll
        for(int i=0;i<4;i++)v+=a->comb[i*4+j]*h[i];
        auto u=narrow(v+a->post[j]*y);
        a->h[j][k]=u;
        sum+=a->pre[j]*widen(u);
    }
    a->work.x[k]=narrow(sum);
}

// Refusal variant of fold_router: one 1024-lane workgroup per row.
__global__ __launch_bounds__(1024) void fold_router_ref(State* a,const State* other){
    a+=blockIdx.y; other+=blockIdx.y;
    const U *p=a->a,*q=other->a;
    float d=0;
    for(int k=threadIdx.x;k<5120;k+=1024)d+=ds::refusal_r[k]*widen(narrow(widen(p[k])+widen(q[k])));
    d=ds::total<1024>(d)*ds::refusal_s;
    for(int k=threadIdx.x;k<5120;k+=1024){
        float y=widen(narrow(widen(p[k])+widen(q[k])))-d*ds::refusal_r[k];
        float h[4],sum=0;
        #pragma unroll
        for(int i=0;i<4;i++)h[i]=widen(a->h[i][k]);
        #pragma unroll
        for(int j=0;j<4;j++){
            float v=0;
            #pragma unroll
            for(int i=0;i<4;i++)v+=a->comb[i*4+j]*h[i];
            auto u=narrow(v+a->post[j]*y);
            a->h[j][k]=u;
            sum+=a->pre[j]*widen(u);
        }
        a->work.x[k]=narrow(sum);
    }
}
// Keep the original 256-lane reduction tree. Publish the inputs here
// so the host writes can overlap scoring. The route completion event
// still guards all host reads of the mapped Post.
__global__ void publish_inputs(State* a,const float* norm,ds::Post* dest){
    int i=threadIdx.x;
    U* x=a[blockIdx.x].work.x;
    float v[20],sq=0;
    #pragma unroll
    for(int j=0;j<20;j++){
        v[j]=widen(x[i+j*256]);
        sq+=v[j]*v[j];
    }
    float inv=1.f/sqrtf(ds::total<256>(sq)/5120.f+1e-20f);
    #pragma unroll
    for(int j=0;j<20;j++){
        int k=i+j*256;
        U q=narrow(v[j]*inv*norm[k]);
        x[k]=q;
        dest[blockIdx.x].x[k]=q;
    }
}
// Each wave writes six winners in descending key order, breaking
// ties on expert ID. Across waves, earlier slots have lower IDs on
// a tie too. Four lanes divide the 72 comparisons for each candidate.
__global__ void parallel_choices(State* a,const float* bias,ds::Post* post){
    a+=blockIdx.x;
    auto* dst=post?post+blockIdx.x:nullptr;
    __shared__ float vals[384],ranks[384],value[72];
    __shared__ int selected[6],candidate[72];
    int i=threadIdx.x;
    float z=a->score[i],v=sqrtf(z>20.f?z:log1pf(expf(z)));
    float key=v+bias[i];
    vals[i]=v;ranks[i]=key;
    __syncthreads();
    int better=0,base=(i/32)*32;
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
    if(i<288){
        int pos=i/4,lane=i%4,rank=0;
        float q=value[pos];
        #pragma unroll
        for(int j=0;j<72;j+=4){
            int k=j+lane;
            rank+=value[k]>q || (value[k]==q && k<pos);
        }
        rank+=__shfl_xor(rank,2,32);
        rank+=__shfl_xor(rank,1,32);
        if(!lane && rank<6)selected[rank]=candidate[pos];
    }
    __syncthreads();
    if(i<6){
        float den=0;
        for(int k=0;k<6;k++)den+=vals[selected[k]];
        auto& route=a->work.route;
        route.id[i]=selected[i];
        route.weights[i]=vals[selected[i]]*(1.5f/(den+1e-20f));
        if(post){
            dst->route.id[i]=selected[i];
            dst->route.weights[i]=route.weights[i];
        }
    }
}
void route(State* a,const State* b,int n,const ds::Layer& l,ds::Post* post,int opt,Stream s){
    if((opt&12)!=12 || n>6)throw std::runtime_error("grouped routing configuration");
    if(post && (opt&1) && l.router_mode==3 && n>=2 && n<=4){
        if(ds::refusal_enabled())fold_router_ref<<<dim3(1,n),1024,0,s>>>(a,b);
        else fold_router<<<dim3(40,n),128,0,s>>>(a,b);
        publish_inputs<<<n,256,0,s>>>(a,l.ffn.norm,post);
        if(n==3)router_fixed<3,20,1><<<384,32,0,s>>>(a,l.router_bf);
        else fixed_router<16>(a,l.router_bf,n,s);
        parallel_choices<<<n,384,0,s>>>(a,l.correction,post);
        return;
    }
    if(ds::refusal_enabled())join_rows_ref<false><<<dim3(1,n),1024,0,s>>>(a,b);
    else join_rows<false><<<dim3(20,n),256,0,s>>>(a,b);
    normalize_router<<<n,256,0,s>>>(a,l.ffn.norm);
    // Mode 3 is the losslessly packed BF16 scoring matrix. Keep the
    // original order and unroll independent rows and 16 input steps.
    if(l.router_mode==3)fixed_router<16>(a,l.router_bf,n,s);
    else if(l.router_mode)score_rows<<<96,128,0,s>>>(a,l.router_bf,n);
    else score_rows<<<96,128,0,s>>>(a,l.router,n);
    if(opt&1)choices<true><<<n,384,0,s>>>(a,l.correction,post);
    else choices<false><<<n,384,0,s>>>(a,l.correction,post);
}
// After all resident groups have consumed their gates, the all[]
// scratch becomes available for the tail of each host projection.
__global__ void join_tail(ds::State* a,Masks masks,const ds::U* host,int first){
    int t=blockIdx.y;
    ds::gather_body(a+t,masks.row[t],int(blockIdx.x)*256<first?host+t*6*D:a[t].all[0]);
}
void gather_partial(ds::State* a,int n,Masks masks,const ds::U* host,int first,ds::Stream s){
    join_tail<<<dim3(20,n),256,0,s>>>(a,masks,host,first);
}
__global__ void combine_rows(State* a,Masks masks,const U* cold){
    ds::gather_body(a+blockIdx.y,masks.row[blockIdx.y],cold+blockIdx.y*6*5120);
}
void gather(State* a,int n,Masks masks,const U* cold,Stream s){
    combine_rows<<<dim3(20,n),256,0,s>>>(a,masks,cold);
}
}
#include "verify_cache.inc"
#include "verify_experts.inc"

namespace verify {
// Each wave shares one input across eight adjacent down rows. The
// last 128 inputs occupy four lanes per row, using all 32 lanes.
constexpr int tail_rows=8,tail_waves=2;
__global__ void down_tail(ds::State* a,Partial p,const byte* pool,const ds::U* input){
    int j=blockIdx.y,row=(blockIdx.x*tail_waves+threadIdx.x/32)*tail_rows;
    int lane=threadIdx.x%32,loc=p.location[j];
    auto w=pool+(p.slot[j]*(D-p.first)+row)*mx::Active::down;
    const ds::U* x[1]={input+j*F};
    ds::U y[tail_rows][1];
    dot_rows<F,1,tail_rows>(w,x,lane,y);
    if(!lane){
        #pragma unroll
        for(int m=0;m<tail_rows;m++)a[loc/6].all[loc%6][p.first+row+m]=y[m][0];
    }
}
void finish_partial(ds::State* a,Partial p,const byte* pool,const ds::U* x,ds::Stream s){
    constexpr int block=tail_rows*tail_waves;
    if(p.first<0 || p.first>=D || (D-p.first)%block)throw std::runtime_error("unaligned expert split");
    down_tail<<<dim3((D-p.first)/block,p.rows),tail_waves*32,0,s>>>(a,p,pool,x);
}
// Turn a finite FP32 score into an order-preserving key. Collapse both
// zeros and rank NaN or infinity above all finite scores for rejection.
// For identical scores the lower token ID wins, including across ranks.
__device__ inline Peak ordered(float x,unsigned id){
    unsigned bits=__float_as_uint(x),mag=bits&0x7fffffffu;
    unsigned k=bits^(bits>>31?0xffffffffu:0x80000000u);
    if(!mag)k=0x80000000u;
    if(mag>=0x7f800000u)k=0xffffffffu;
    return (Peak(k)<<32)|(~id);
}
__device__ inline Peak wave_peak(Peak v){
    #pragma unroll
    for(int step=16;step;step>>=1){
        auto q=__shfl_xor(v,step,32);
        v=q>v?q:v;
    }
    return v;
}
template<int parts,int threads,int vec> __global__ void peaks(const ds::State* a,Peak* out){
    constexpr int stride=parts*threads*vec;
    int lane=threadIdx.x,row=blockIdx.y;
    Peak best=0;
    using V=float __attribute__((ext_vector_type(vec)));
    static_assert(half_vocab%vec==0 && threads%32==0);
    for(int i=(blockIdx.x*threads+lane)*vec;i<half_vocab;i+=stride){
        V values;
        __builtin_memcpy(&values,a[row].logits+i,sizeof(V));
        #pragma unroll
        for(int j=0;j<vec;j++){
            auto q=ordered(values[j],i+j);
            best=q>best?q:best;
        }
    }
    best=wave_peak(best);
    if constexpr(threads>32){
        __shared__ Peak partial[threads/32];
        if(!(lane&31))partial[lane/32]=best;
        __syncthreads();
        if(lane>=32)return;
        best=wave_peak(lane<threads/32?partial[lane]:0);
    }
    if(!lane)out[row*parts+blockIdx.x]=best;
}
void local_peaks(const ds::State* a,int n,Peak* out,ds::Stream s){
    peaks<peak_parts,256,4><<<dim3(peak_parts,n),256,0,s>>>(a,out);
}
}

