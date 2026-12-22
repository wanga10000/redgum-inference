#include "verify_device.hip"
#include "spark_gpu.h"
namespace spark_gpu {
using ds::widen;
using ds::narrow;
constexpr int stride=sizeof(State)/sizeof(U);
constexpr int H=5120,V=129280,N=5;

// One wave per row, five independent accumulators. Both context and
// queries use BF16 weights here. Mode 5 expands the same values in registers.
template<int K,int Batch=5,bool Fixed=false> __global__ void dense(const U* w,const U* x,U* y,int pitch,int step,int n,int rows,int start){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    int g=blockIdx.y;
    if(r>=rows)return;
    w+=(g*rows+r)*K;
    x+=g*K;
    y+=g*rows+r;
    using Vec=U __attribute__((ext_vector_type(8)));
    float acc[Batch]={};
    for(int k=lane*8;k<K;k+=256){
        Vec v;
        __builtin_memcpy(&v,w+k,16);
        #pragma unroll
        for(int t=0;t<Batch;t++)if(Fixed || t<n){
            int i=start<0?t:((start+t)&127);
            Vec u;
            __builtin_memcpy(&u,x+i*pitch+k,16);
            #pragma unroll
            for(int j=0;j<8;j++)acc[t]=fmaf(widen(v[j]),widen(u[j]),acc[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<Batch;t++)if(Fixed || t<n){
        float v=ds::sum(acc[t]);
        if(!lane)y[t*step]=narrow(v);
    }
}
#include "spark_projection.inc"
template<int K,int Batch=5> void product_rows(const U* w,const U* x,U* y,int rows,Stream s,int groups=1,
        int pitch=stride,int step=stride,int n=Batch,int start=-1){
    launch_projection<K,Batch>(w,x,y,rows,s,groups,pitch,step,n,start);
}
__global__ void rotate_keys(const U* k,U* ring,int pos,int pitch,bool query){
    int t=blockIdx.x,j=threadIdx.x;
    float x=widen(narrow(ds::rotated(k+t*pitch,j,pos+t,false)));
    int row=query?t+128:((pos+t)&127);
    ring[row*512+j]=ds::roundtrip<false>(x);
}
void seed(Device d,const U* taps,int start,int n,Stream s){
    if(n<1 || n>6 || start<0 || start+n>flash256::capacity)throw std::runtime_error("draft input range");
    product_rows<15360,6>(d.main,taps,d.context,H,s,1,15360,H,n,start);
    ds::rms<H><<<n,256,0,s>>>(d.context,d.norm);
    for(auto& l:d.l){
        product_rows<H,6>(l.kv,d.context,d.keys,512,s,1,H,512,n);
        ds::rms<512><<<n,256,0,s>>>(d.keys,l.kv_norm);
        rotate_keys<<<n,512,0,s>>>(d.keys,l.cache,start,512,false);
    }
}
__global__ void mix_rows(State* a,ds::Link link){
    ds::link_waves(a+blockIdx.y,link);
}
void attention(Device d,int layer,int anchor,Stream s){
    auto& l=d.l[layer];
    auto a=d.a;
    verify::prepare_head<<<N,256,0,s>>>(a,l.attn.norm);
    mix_rows<<<dim3(50,N),128,0,s>>>(a,l.attn);
    product_rows<H>(l.qa,a->x,a->qr,1280,s);
    product_rows<H>(l.kv,a->x,a->key,512,s);
    verify::normalization<<<dim3(3,N),256,0,s>>>(a,l.qr_norm,l.kv_norm,l.attn);
    product_rows<1280>(l.qb,a->qr,d.query,16384,s,1,stride,16384);
    rotate_keys<<<N,512,0,s>>>(a->key,l.cache,anchor,stride,true);
    ds::attend<1,true><<<dim3(32,N),256,0,s>>>(d.query,l.sink,l.cache,l.cache+128*512,
        nullptr,anchor,0,-1,nullptr,anchor);
    product_rows<4096>(l.oa,d.query,a->oa,1024,s,4,16384,stride);
    product_rows<4096>(l.ob,a->oa,a->a,H,s);
}
__global__ void ff_input(State* a,const float* norm){
    a+=blockIdx.x;
    ds::collapse_norm_body(a,a->work.x,norm);
}
__global__ void draft_router(State* a,const float* w){
    a+=blockIdx.y;
    int e=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    float z=0;
    for(int i=lane;i<H;i+=32)z=fmaf(w[H*e+i],widen(a->work.x[i]),z);
    z=ds::sum(z);
    if(!lane)a->score[e]=z;
}
__global__ void rank_three(State* a,const float* bias){
    a+=blockIdx.x;
    int i=threadIdx.x;
    __shared__ float weights[128],scores[128];
    float z=a->score[i];
    float v=sqrtf(z>20.f?z:log1pf(expf(z)));
    weights[i]=v;
    float key=v+bias[i];
    scores[i]=key;
    __syncthreads();
    int better=0;
    for(int j=0;j<128;j++)better+=(scores[j]>key || (scores[j]==key && j<i));
    auto& route=a->work.route;
    if(better<3)route.id[better]=i;
    __syncthreads();
    if(i<3){
        float denom=0;
        for(int j=0;j<3;j++)denom+=weights[route.id[j]];
        route.weights[i]=weights[route.id[i]]*(1.5f/(denom+1e-20f));
    }
}
// A draft layer routes five positions to three experts each. Each thread
// owns one of these 15 assignments. Pack two matching destinations into
// one byte. Only the first assignment of each pair launches useful work.
// The scratch area for link_waves is dead after balance and available
// until the next layer. Small integers are represented exactly in FP32.
static_assert(N*3==15);
__global__ void group_draft(State* a,int count){
    int id=threadIdx.x;
    if(id>=count)return;
    int key=a[id/3].work.route.id[id%3];
    int before=0,next=0;
    #pragma unroll
    for(int j=0;j<15;j++){
        if(j>=count || key!=a[j/3].work.route.id[j%3])continue;
        if(j<id)before++;
        if(j>id && !next)next=j+1;
    }
    a->raw[id]=float(before%2?0:(id+1)|(next<<4));
}
constexpr int gates_per_wave=2,outputs_per_wave=8,draft_waves=4;
template<int K,int C> __device__ __forceinline__ void draft_group(
        State* a,const B* weights,const float* table,int packed){
    constexpr int G=gates_per_wave,O=outputs_per_wave,Waves=draft_waves;
    int lane=threadIdx.x%32,row=blockIdx.x*Waves+threadIdx.x/32;
    const U* x[C];U* y[C];
    #pragma unroll
    for(int i=0;i<C;i++){
        int id=((packed>>(4*i))&15)-1;
        auto& b=a[id/3];
        x[i]=K==H?b.work.x:b.all[id%3];
        y[i]=K==H?b.all[id%3]:b.gpu[id%3];
    }
    auto base=weights+a[blockIdx.y/3].work.route.id[blockIdx.y%3]*mx::Raw::unit;
    if constexpr(K==F){
        auto p=base+2*mx::Raw::matrix+row*O*mx::Raw::down;
        U v[O][C];
        verify::dot_rows<F,C,O,false>(p,x,lane,v);
        if(!lane){
            #pragma unroll
            for(int t=0;t<C;t++){
                #pragma unroll
                for(int i=0;i<O;i++)y[t][row*O+i]=v[i][t];
            }
        }
    }else{
        auto p=base+row*G*mx::Raw::gate;
        U v[2*G][C];
        verify::dot_rows<H,C,2*G,false,G>(p,x,lane,v);
        #pragma unroll
        for(int t=0;t<C;t++){
            #pragma unroll
            for(int i=0;i<G;i++){
                U z=narrow(table[v[i][t]]*fminf(10.f,fmaxf(-10.f,widen(v[G+i][t]))));
                if(!lane)y[t][row*G+i]=z;
            }
        }
    }
}
template<int K> __global__ void grouped_experts(State* a,const B* w,const float* table){
    int v=int(a->raw[blockIdx.y]);
    if(!v)return;
    if(v>=16)draft_group<K,2>(a,w,table,v);
    else draft_group<K,1>(a,w,table,v);
}
void routed_experts(State* a,const B* w,const float* table,ds::Stream s,int rows=N){
    constexpr int g=draft_waves*gates_per_wave,h=draft_waves*outputs_per_wave;
    static_assert(F%g==0 && H%h==0);
    group_draft<<<1,32,0,s>>>(a,3*rows);
    grouped_experts<H><<<dim3(F/g,rows*3),32*draft_waves,0,s>>>(a,w,table);
    grouped_experts<F><<<dim3(H/h,rows*3),32*draft_waves,0,s>>>(a,w,table);
}

__global__ void shared_act(State* a,const float* table){
    int k=blockIdx.x*128+threadIdx.x;
    a+=blockIdx.y;
    a->inner[k]=narrow(table[a->gated[k]]*fminf(10.f,fmaxf(-10.f,widen(a->gated[k+F]))));
}
__global__ void add_four(State* a){
    a+=blockIdx.y;
    int k=blockIdx.x*256+threadIdx.x;
    float v=0;
    for(int j=0;j<3;j++)v=fmaf(a->work.route.weights[j],widen(a->gpu[j][k]),v);
    a->ffn[k]=narrow(widen(narrow(v))+widen(a->shared[k]));
}
// Row zero holds the anchor. Every later row starts from the same noise
// vector, uploaded once to row one. Nothing here writes either source.
__global__ void initialize_group(State* a){
    int k=blockIdx.x*256+threadIdx.x;
    U v=a[blockIdx.y!=0].x[k];
    auto& dst=a[blockIdx.y];
    if(blockIdx.y>1)dst.x[k]=v;
    #pragma unroll
    for(int j=0;j<4;j++)dst.h[j][k]=v;
    if(k<4)dst.pre[k]=k==0?1.f:0.f;
}
void start_group(State* a,Stream s){
    initialize_group<<<dim3(20,N),256,0,s>>>(a);
}
void experts(Device d,int layer,const State* peer,Stream s,bool grouped){
    auto& l=d.l[layer];
    auto a=d.a;
    if(grouped)verify::join_rows<false><<<dim3(20,N),256,0,s>>>(a,peer);
    else for(int i=0;i<N;i++)ds::residual<<<20,256,0,s>>>(a+i,peer[i].a,a[i].a);
    ff_input<<<N,256,0,s>>>(a,l.ffn.norm);
    mix_rows<<<dim3(50,N),128,0,s>>>(a,l.ffn);
    ds::balance<true><<<dim3(1,N),32,0,s>>>(a,l.ffn);
    draft_router<<<dim3(32,N),128,0,s>>>(a,l.router);
    rank_three<<<N,128,0,s>>>(a,l.bias);
    product_rows<H>(l.gu,a->work.x,a->gated,2*F,s);
    shared_act<<<dim3(F/128,N),128,0,s>>>(a,d.table);
    product_rows<F>(l.down,a->inner,a->shared,H,s);
    routed_experts(a,l.weights,d.table,s);
    add_four<<<dim3(20,N),256,0,s>>>(a);
}
// Greedy Markov walk over the complete vocabulary. Each row uses the
// previous proposed token. Only proposals depend on these scores.
__global__ void markov(Device d,const State* peer,int anchor,int t){
    int r=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31;
    int prev=t?d.path[t-1]:anchor;
    using Vec=U __attribute__((ext_vector_type(8)));
    Vec a,b;
    __builtin_memcpy(&a,d.prev+prev*256+lane*8,16);
    __builtin_memcpy(&b,d.next+r*256+lane*8,16);
    float acc=0;
    for(int j=0;j<8;j++)acc=fmaf(widen(a[j]),widen(b[j]),acc);
    float score=ds::sum(acc);
    if(!lane)d.scores[t*V+r]=score+(r<V/2?d.a[t].logits[r]:peer[t].logits[r-V/2]);
}
__global__ void best(Device d,int t){
    __shared__ int ids[256];
    __shared__ float vals[256],other[256];
    int i=threadIdx.x,id=0;
    float m=-__builtin_inff(),second=m;
    for(int j=i;j<V;j+=256){
        float score=d.scores[t*V+j];
        if(score>m){second=m;id=j;m=score;}
        else second=fmaxf(second,score);
    }
    ids[i]=id;vals[i]=m;other[i]=second;
    for(int k=128;k;k/=2){
        __syncthreads();
        if(i<k){
            if(vals[i+k]>m || (vals[i+k]==m && ids[i+k]<id)){
                other[i]=second=fmaxf(m,other[i+k]);
                vals[i]=m=vals[i+k];ids[i]=id=ids[i+k];
            }else other[i]=second=fmaxf(second,vals[i+k]);
        }
    }
    if(!i){d.path[t]=id;d.margin[t]=m-second;}
}
void walk(Device d,const State* peer,int anchor,Stream s){
    for(int i=0;i<N;i++){
        markov<<<V/8,256,0,s>>>(d,peer,anchor,i);
        best<<<1,256,0,s>>>(d,i);
    }
}
#include "spark_walk.inc"
// Both contexts read each weight once. Every row keeps the arithmetic of
// the five-row path. Only the key windows and positions are per context.
template<int K> void project_pair(const U* w,const U* x,U* y,int rows,Stream s,int groups=1,
        int pitch=stride,int step=stride){
    if(!packed_projection() || rows%32)throw std::runtime_error("paired draft projection");
    packed_dense<K,2*N><<<dim3(rows/4,groups),128,0,s>>>(w,x,y,pitch,step,rows,-1);
}
void attention_pair(Device d,int layer,const int* anchors,U* const* caches,Stream s){
    constexpr int M=2*N;
    auto& l=d.l[layer];
    auto a=d.a;
    verify::prepare_head<<<M,256,0,s>>>(a,l.attn.norm);
    mix_rows<<<dim3(50,M),128,0,s>>>(a,l.attn);
    project_pair<H>(l.qa,a->x,a->qr,1280,s);
    project_pair<H>(l.kv,a->x,a->key,512,s);
    verify::normalization<<<dim3(3,M),256,0,s>>>(a,l.qr_norm,l.kv_norm,l.attn);
    project_pair<1280>(l.qb,a->qr,d.query,16384,s,1,stride,16384);
    for(int i=0;i<2;i++){
        auto cache=caches[i];
        rotate_keys<<<N,512,0,s>>>(a[i*N].key,cache,anchors[i],stride,true);
        ds::attend<1,true><<<dim3(32,N),256,0,s>>>(d.query+i*N*16384,l.sink,cache,cache+128*512,
            nullptr,anchors[i],0,-1,nullptr,anchors[i]);
    }
    project_pair<4096>(l.oa,d.query,a->oa,1024,s,4,16384,stride);
    project_pair<4096>(l.ob,a->oa,a->a,H,s);
}
void experts_pair(Device d,int layer,const State* peer,Stream s,int rows){
    constexpr int M=2*N;
    auto& l=d.l[layer];
    auto a=d.a;
    verify::join_rows<false><<<dim3(20,M),256,0,s>>>(a,peer);
    ff_input<<<M,256,0,s>>>(a,l.ffn.norm);
    mix_rows<<<dim3(50,M),128,0,s>>>(a,l.ffn);
    ds::balance<true><<<dim3(1,M),32,0,s>>>(a,l.ffn);
    draft_router<<<dim3(32,M),128,0,s>>>(a,l.router);
    rank_three<<<M,128,0,s>>>(a,l.bias);
    project_pair<H>(l.gu,a->work.x,a->gated,2*F,s);
    shared_act<<<dim3(F/128,M),128,0,s>>>(a,d.table);
    project_pair<F>(l.down,a->inner,a->shared,H,s);
    for(int i=0;i<2;i++){
        routed_experts(a+i*N,l.weights,d.table,s,rows);
        add_four<<<dim3(20,rows),256,0,s>>>(a+i*N);
    }
}
// The head takes adjacent rows. Move the second context's first rows down.
// One lane copies them in order, so overlapping ranges stay correct.
__global__ void compact_rows(State* a){
    int k=blockIdx.x*256+threadIdx.x;
    for(int t=0;t<pair_rows;t++){
        for(int j=0;j<4;j++)a[pair_rows+t].h[j][k]=a[N+t].h[j][k];
        if(k<4)a[pair_rows+t].pre[k]=a[N+t].pre[k];
    }
}
void compact_pair(State* a,Stream s){compact_rows<<<20,256,0,s>>>(a);}
// Each context has its own anchor, path and stopping condition.
void walk_pair(Device d,const State* peer,const int* anchors,Stream s,float threshold){
    for(int i=0;i<2;i++){
        for(int t=0;t<pair_rows;t++){
            strip<16,4><<<V/64,128,0,s>>>(d,peer,anchors[i],t,threshold);
            pick<256,128,false><<<256,128,0,s>>>(d,t,threshold);
            pick<256,256,true><<<1,256,0,s>>>(d,t,threshold);
        }
        d.a+=pair_rows;peer+=pair_rows;
        d.scores+=pair_rows*V;d.margin+=pair_rows;d.path+=pair_rows;
    }
}
}
