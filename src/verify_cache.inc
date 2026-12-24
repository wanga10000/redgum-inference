// Verification across several causal positions. First publish all new rows.
// For any older row clobbered by a later candidate, read its saved copy.
// Compressed histories never wrap and each query uses its own valid length.
namespace verify {
using ds::Index;
__global__ void store_window(State* a,U* ring,int start,int ratio){
    int row=blockIdx.x,j=threadIdx.x,pos=start+row;
    float x=widen(narrow(ds::rotated(a[row].key,j,pos,ratio!=0)));
    ring[(pos&127)*512+j]=ds::roundtrip<false>(x);
}
__global__ void compress_rows(State* a,const U* w){
    a+=blockIdx.y;
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    float v=0;
    for(int k=lane;k<5120;k+=32)v+=widen(a->x[k])*widen(w[r*5120+k]);
    v=ds::sum(v);
    if(!lane)a->raw[r]=v;
}
__global__ void compress_pairs(State* a,Undo* undo,const float* pair,int group,int start,int ratio,const float* norm,int offset){
    int t=blockIdx.x,j=threadIdx.x,pos=start+t;
    auto p=a[t].raw;
    int row=(((start-offset)&1)+offset+t)/2;
    if(ratio==2 && !(pos&1)){
        auto q=undo->pair[group][row];
        for(int i=j;i<1024;i+=256)q[i]=p[i];
        return;
    }
    float values[2],sq=0;
    for(int i=0;i<2;i++){
        int k=j+256*i;
        float x=p[k];
        if(ratio==2){
            // The preceding even position may be in the first half.
            // Its raw state can already be in use by a later layer.
            const float* old=t?a[t-1].raw:offset?undo->pair[group][row]:pair;
            float g=ds::sigmoid(old[k+512]-p[k+512]);
            x=g*old[k]+(1.f-g)*x;
        }
        values[i]=widen(narrow(x));
        sq+=values[i]*values[i];
    }
    float inv=1.f/sqrtf(ds::total<256>(sq)/512.f+1e-20f);
    for(int i=0;i<2;i++){
        int k=j+256*i;
        a[t].latent[k]=narrow(values[i]*inv*norm[k]);
    }
}
__global__ void store_pooled(State* a,U* cache,int start,int ratio){
    int t=blockIdx.x,j=threadIdx.x,end=start+t+1;
    if(end%ratio)return;
    float x=widen(narrow(ds::rotated(a[t].latent,j,end-ratio,true)));
    cache[(end/ratio-1)*512+j]=ds::roundtrip<true>(x);
}
template<int K> __global__ void project_index(State* a,Index* ix,const U* w,int start,int ratio){
    int t=blockIdx.y,valid=start+t+1;
    if constexpr(K==512){if(valid%ratio)return;}
    else if(valid/ratio<=512)return;
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    auto x=K==512?a[t].latent:K==1280?a[t].qr:a[t].x;
    auto dst=K==512?ix[t].key:K==1280?ix[t].q:ix[t].weight;
    float v=0;
    for(int k=lane;k<K;k+=32)v+=widen(x[k])*widen(w[r*K+k]);
    v=ds::sum(v);
    if(!lane)dst[r]=narrow(v);
}
__global__ void norm_index(Index* ix,const float* norm,int start,int ratio){
    int t=blockIdx.x,k=threadIdx.x;
    if((start+t+1)%ratio)return;
    float x=k<128?widen(ix[t].key[k]):0.f;
    float inv=1.f/sqrtf(ds::total<256>(x*x)/128.f+1e-20f);
    if(k<128)ix[t].key[k]=narrow(x*inv*norm[k]);
}
__global__ void update_index(Index* ix,U* keys,int start,int ratio){
    int t=blockIdx.y,end=start+t+1;
    if(end%ratio)return;
    ds::index_rotate_body(ix[t].key,keys+(end/ratio-1)*128,end-ratio);
}
__global__ void rotate_index(Index* ix,int start,int ratio){
    int t=blockIdx.y;
    if((start+t+1)/ratio<=512)return;
    ds::index_rotate_body(ix[t].q,ix[t].q,start+t);
}
__global__ void peak_scores(Index* ix,int start){
    int t=blockIdx.y,n=start+t+1,b=blockIdx.x*256+threadIdx.x;
    if(n<=16384 || b*8>=n)return;
    float v=-INFINITY;
    for(int i=b*8;i<min(n,b*8+8);i++)v=fmaxf(v,ix[t].scores[i]);
    ix[t].blocks[b]=b==(n-1)/8?INFINITY:v;
}
}
namespace ds {
// Exclusive scan over eight wave32s. Each wave computes its own
// prefix over the eight totals so no third workgroup barrier is needed.
// Publish the group totals before reading them. The caller must barrier
// before reusing the shared scratch.
__device__ __forceinline__ int prefix_wave(int value){
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int i=1;i<=16;i*=2){
        int prev=__shfl_up(value,i,32);
        if(lane>=i)value+=prev;
    }
    return value;
}
__device__ __forceinline__ int prefix_base(int* sums){
    int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    int x=lane<wave?sums[lane]:0;
    #pragma unroll
    for(int i=4;i;i>>=1)x+=__shfl_xor(x,i,32);
    return __shfl(x,0,32);
}
template<bool blocks> __device__ void select_group(const float* score,int n,int k,int* out){
    __shared__ int hist[256],above[8],equal[8],remaining;
    __shared__ W prefix;
    int t=threadIdx.x,wave=t>>5,lane=t&31;
    if(!t){remaining=k;prefix=0;}
    __syncthreads();
    for(int shift=24;shift>=0;shift-=8){
        int want=remaining;
        W cut=prefix;
        hist[t]=0;
        __syncthreads();
        W mask=shift==24?0:~0u<<(shift+8);
        for(int i=t;i<n;i+=256){
            W v=order(score[i]);
            if((v&mask)==cut)atomicAdd(&hist[(v>>shift)&255],1);
        }
        __syncthreads();
        int count=hist[255-t];
        int acc=prefix_wave(count);
        if(lane==31)above[wave]=acc;
        __syncthreads();
        int last=prefix_base(above)+acc;
        if(last-count<want && want<=last){
            remaining=want-(last-count);
            prefix=cut|(W(255-t)<<shift);
        }
        __syncthreads();
    }
    // Contiguous input chunks keep equal scores in position order.
    int size=(n+255)/256;
    if constexpr(blocks)size=(size+7)&~7;
    int start=size*t,end=min(n,start+size);
    int a=0,b=0;
    W cut=prefix;
    for(int i=start;i<end;i++){
        W v=order(score[i]);a+=v>cut;b+=v==cut;
    }
    int x=prefix_wave(a),y=prefix_wave(b);
    if(lane==31){above[wave]=x;equal[wave]=y;}
    __syncthreads();
    int gt=prefix_base(above)+x-a;
    int eq=prefix_base(equal)+y-b;
    int pos=gt+min(remaining,eq),left=max(0,remaining-eq),word=0;
    for(int i=start;i<end;i++){
        W v=order(score[i]);
        bool keep=v>cut || (v==cut && left-->0);
        if constexpr(blocks){
            word|=int(keep)<<(i&7);
            if((i&7)==7 || i+1==end){out[i>>3]=word;word=0;}
        }else if(keep)out[pos++]=i;
    }
}

}
namespace verify {
// WANGA_SPEED_8: score only the chosen blocks. Reuses blocks[] and keep[].
static_assert(flash256::mask_words>=2048 && flash256::capacity/8>=16384);
constexpr int compact_from=32768;
// WANGA_SPEED_10: the best 512 positions of layer 20 are all in the blocks it
// has just chosen, because at most 511 blocks and the last one rank before
// theirs. Collect the scores of those blocks for compact_rows.
template<bool scores> __global__ void compact_blocks(Index* ix,int start){
    Index& row=ix[blockIdx.x];
    int n=start+blockIdx.x+1;
    ds::select_body<false>(row.blocks,(n+7)/8,2048,row.keep);
    if constexpr(scores){
        __syncthreads();
        int count=ds::compact_count(row.keep,n);
        for(int i=threadIdx.x;i<count;i+=256)row.blocks[i]=row.scores[ds::compact_pos(row.keep,i)];
    }
}
__global__ void compact_rows(Index* ix,int start){
    Index& row=ix[blockIdx.x];
    ds::select_body<false>(row.blocks,ds::compact_count(row.keep,start+blockIdx.x+1),512,row.selected);
    __syncthreads();
    for(int i=threadIdx.x;i<512;i+=256)row.selected[i]=ds::compact_pos(row.keep,row.selected[i]);
}
template<bool filter> __global__ void select_rows(Index* ix,int start,int ratio){
    int t=blockIdx.x,n=(start+t+1)/ratio;
    if constexpr(filter){
        if(n>16384)ds::select_body<true>(ix[t].blocks,(n+7)/8,2048,ix[t].keep);
    }else if(n>512)ds::select_body<false>(ix[t].scores,n,512,ix[t].selected);
}
// Keep the original kernel for longer lists and all prompt batches.
// Use one dispatch per group so no workgroup can switch mid-scan.
template<bool filter> __global__ void short_rows(Index* ix,int start,int ratio){
    int t=blockIdx.x,n=(start+t+1)/ratio;
    if constexpr(filter){
        if(n>16384)ds::select_group<true>(ix[t].blocks,(n+7)/8,2048,ix[t].keep);
    }else if(n>512)ds::select_group<false>(ix[t].scores,n,512,ix[t].selected);
}
// Consecutive queries share BF16 loads. One wave per row retains the
// scalar lane order, reduction tree, and output rounding.
template<int N,int K,int Steps,bool Query>
__device__ __forceinline__ void same_row(State* __restrict__ a,Index* __restrict__ ix,
        const U* __restrict__ w,int r,int start,int ratio){
    int lane=threadIdx.x&31;
    float v[N]{};
    #pragma unroll Steps
    for(int k=lane;k<K;k+=32){
        float b=widen(w[r*K+k]);
        #pragma unroll
        for(int j=0;j<N;j++){
            auto x=K==1280?a[j].qr:a[j].x;
            v[j]+=widen(x[k])*b;
        }
    }
    #pragma unroll
    for(int j=0;j<N;j++){
        float y=ds::sum(v[j]);
        if(!lane){
            if constexpr(Query){
                if((start+j+1)/ratio>512){
                    if constexpr(K==1280)ix[j].q[r]=narrow(y);
                    else ix[j].weight[r]=narrow(y);
                }
            }else a[j].raw[r]=y;
        }
    }
}
template<int N,int Steps,int B>
__global__ void same_compress(State* a,const U* w){
    int row=blockIdx.x*(B/32)+threadIdx.x/32;
    same_row<N,5120,Steps,false>(a,nullptr,w,row,0,1);
}
template<int N,int Steps,int B>
__global__ void same_queries(State* a,Index* ix,const U* iq,const U* weights,int start,int ratio){
    int r=blockIdx.x*(B/32)+threadIdx.x/32;
    if(r<32)same_row<N,5120,Steps,true>(a,ix,weights,r,start,ratio);
    else same_row<N,1280,Steps,true>(a,ix,iq,r-32,start,ratio);
}

template<int N> void query_rows(State* a,Index* ix,int start,int ratio,const ds::Layer& l,Stream s){
    same_queries<N,20,128><<<1032,128,0,s>>>(a,ix,l.iq,l.iweights,start,ratio);
}
void index_rows(State* a,Index* ix,int start,int n,int ratio,const ds::Layer& l,Stream s){
    if(l.ik){
        project_index<512><<<dim3(32,n),128,0,s>>>(a,ix,l.ik,start,ratio);
        norm_index<<<n,256,0,s>>>(ix,l.inorm,start,ratio);
        update_index<<<dim3(1,n),128,0,s>>>(ix,l.keys,start,ratio);
    }
    int len=(start+n)/ratio;
    if(len<=512)return;
    if(n==1)query_rows<1>(a,ix,start,ratio,l,s);
    else if(n==2)query_rows<2>(a,ix,start,ratio,l,s);
    else if(n==3)query_rows<3>(a,ix,start,ratio,l,s);
    else if(n==4)query_rows<4>(a,ix,start,ratio,l,s);
    else{
        project_index<1280><<<dim3(1024,n),128,0,s>>>(a,ix,l.iq,start,ratio);
        project_index<5120><<<dim3(8,n),128,0,s>>>(a,ix,l.iweights,start,ratio);
    }
    rotate_index<<<dim3(32,n),128,0,s>>>(ix,start,ratio);
    ds::Prompt p{};p.idx=ix;p.start=start;
    const bool compact=wanga::speed(8) && l.index>=20 && start>=compact_from;
    if(compact && l.index>20){
        ds::score_matrix<true,true><<<dim3(128,n),128,0,s>>>(p,l.keys,0,ratio,l.index);
        compact_rows<<<n,256,0,s>>>(ix,start);
        return;
    }
    ds::score_matrix<true><<<dim3((len+127)/128,n),128,0,s>>>(p,l.keys,0,ratio,l.index);
    if(l.index==20 && len>16384){
        peak_scores<<<dim3((len+2047)/2048,n),256,0,s>>>(ix,start);
        if(compact && wanga::speed(10)){
            compact_blocks<true><<<n,256,0,s>>>(ix,start);
            compact_rows<<<n,256,0,s>>>(ix,start);
            return;
        }
        if(compact)compact_blocks<false><<<n,256,0,s>>>(ix,start);
        else if((len+7)/8<=6144)short_rows<true><<<n,256,0,s>>>(ix,start,ratio);
        else select_rows<true><<<n,256,0,s>>>(ix,start,ratio);
    }
    if(len<=6144)short_rows<false><<<n,256,0,s>>>(ix,start,ratio);
    else select_rows<false><<<n,256,0,s>>>(ix,start,ratio);
}
__device__ __forceinline__ int length(int end,int ratio){
    return min(128,end)+(ratio?min(512,end/ratio):0);
}
}
#include "verify_heads.inc"
namespace verify {
__device__ __forceinline__ void prepare_row(State* a,const Index* ix,const Undo* undo,const U* ring,const U* extra,
                        int layer,int ratio,int start,int rows,int offset,int t){
    int pos=start+t,k=threadIdx.x;
    a+=t;
    if(blockIdx.x<32){
        auto q=a->qb+blockIdx.x*512;
        U x=narrow(ds::rotated(q,k,pos,ratio!=0));
        __syncthreads();
        q[k]=x;
        return;
    }
    int group=blockIdx.x-32,history=ratio?(pos+1)/ratio:0;
    int nw=min(128,pos+1),n=nw+min(512,history);
    if(group*8>=n)return;
    ds::Eight v{};
    #pragma unroll
    for(int i=0;i<8;i++){
        int j=8*group+i;
        if(j<nw){
            int row=pos+1-nw+j;
            int replaced=row+128-start;
            v[i]=replaced<rows?undo->ring[layer][offset+replaced][k]:ring[(row&127)*512+k];
        }else if(j<n){
            int id=history>512?ix[t].selected[j-nw]:j-nw;
            v[i]=extra[id*512+k];
        }
    }
    ds::tiles(a)[group*512+k]=v;
}
__global__ void prepare(State* a,const Index* ix,const Undo* undo,const U* ring,const U* extra,
                        int layer,int ratio,int start,int rows,int offset){
    prepare_row(a,ix,undo,ring,extra,layer,ratio,start,rows,offset,blockIdx.y);
}
__global__ void score(State* a,int start,int ratio){
    ds::score_eight_body(a+blockIdx.z,length(start+blockIdx.z+1,ratio));
}
template<class P> __global__ void probabilities(State* a,const float* sink,P start,int ratio){
    ds::probability_body(a+blockIdx.y,sink,length(position(start,blockIdx.y)+1,ratio));
}
__global__ void values(State* a,int start,int ratio){
    int pos=start+blockIdx.z;
    ds::values_eight_body<64>(a+blockIdx.z,length(pos+1,ratio),pos,ratio);
}
static void update_history(State* a,Index* ix,Undo* undo,int start,int n,const ds::Layer& l,Stream s,int offset,int ratio){
    if(l.compressor){
        if(n==1)same_compress<1,16,128><<<128*ratio,128,0,s>>>(a,l.compressor);
        else if(n==2)same_compress<2,16,128><<<128*ratio,128,0,s>>>(a,l.compressor);
        else if(n==3)same_compress<3,16,128><<<128*ratio,128,0,s>>>(a,l.compressor);
        else if(n==4)same_compress<4,16,128><<<128*ratio,128,0,s>>>(a,l.compressor);
        else compress_rows<<<dim3(128*ratio,n),128,0,s>>>(a,l.compressor);
        compress_pairs<<<n,256,0,s>>>(a,undo,l.pair,(l.index-2)/6,start,ratio,l.compress_norm,offset);
        store_pooled<<<n,512,0,s>>>(a,l.compressed,start,ratio);
    }
    if(l.iq)index_rows(a,ix,start,n,ratio,l,s);
}
// Packed decode uses one grid across all clients for window stores,
// rotary queries, KV gather, scores, softmax and the value reduction.
// Compressor updates and index selection remain local to each history.
struct Windows {
    struct Row {
        U *ring,*extra;
        int first,rows,slot;
    } at[width];
};
__global__ void store_packed(State* a,Windows win,Positions pos,int ratio){
    int row=blockIdx.x,j=threadIdx.x,p=pos.at[row];
    float x=widen(narrow(ds::rotated(a[row].key,j,p,ratio!=0)));
    win.at[row].ring[(p&127)*512+j]=ds::roundtrip<false>(x);
}
__global__ void prepare_packed(State* a,const Index* ix,const Undo* undo,
                               Windows win,Positions pos,int layer,int ratio,bool keep){
    int row=blockIdx.y;
    auto w=win.at[row];
    int t=row-w.first;
    if(keep && blockIdx.x>=48 && pos.at[w.first]>=127)return;
    prepare_row(a+w.first,ix+w.first,undo+w.slot,w.ring,w.extra,layer,ratio,
                pos.at[w.first],w.rows,0,t);
}
void cache_packed(State* a,Index* ix,Undo* undo,const Segment* segments,int count,
                  const ds::Layer& layer,Stream s){
    int ratio=layer.index<2?0:layer.index<20?2:1;
    Windows win{};
    Positions positions{};
    int n=0,end=0;
    bool refresh=layer.index<=2 || layer.compressor || layer.iq;
    for(int i=0;i<count;i++){
        auto& g=segments[i];
        end=std::max(end,g.start+g.size);
        for(int t=0;t<g.size;t++){
            positions.at[n]=g.start+t;
            win.at[n++]={g.ring,g.extra,g.offset,g.size,i};
        }
    }
    store_packed<<<n,512,0,s>>>(a,win,positions,ratio);
    if(layer.compressor || layer.iq)for(int i=0;i<count;i++){
        auto& g=segments[i];
        auto view=layer;
        view.keys=g.keys;view.compressed=g.extra;view.pair=g.pair;
        update_history(a+g.offset,ix+g.offset,undo+i,g.start,g.size,view,s,0,ratio);
    }
    int keys=std::min(128,end)+(ratio?std::min(512,end/ratio):0);
    int groups=refresh?(keys+7)/8:16;
    for(int i=0;i<count;i++)if(segments[i].start<127)groups=(keys+7)/8;
    prepare_packed<<<dim3(32+groups,n),512,0,s>>>(a,ix,undo,win,positions,layer.index,ratio,!refresh);
    score_group<4,4,4><<<dim3((keys+31)/32,8,n),128,0,s>>>(a,positions,ratio);
    probabilities<<<dim3(32,n),256,0,s>>>(a,layer.sink,positions,ratio);
    if(keys<512)values_group<2,16><<<dim3(16,16,n),32,0,s>>>(a,positions,ratio);
    else values_group<2,64><<<dim3(16,16,n),32,0,s>>>(a,positions,ratio);
}
static void cache_impl(State* a,Index* ix,Undo* undo,int start,int n,const ds::Layer& l,Stream s,int offset,bool sequence,bool joint=false){
    int ratio=l.index<2?0:l.index<20?2:1;
    store_window<<<n,512,0,s>>>(a,l.ring,start,ratio);
    update_history(a,ix,undo,start,n,l,s,offset,ratio);
    int end=start+n;
    int keys=std::min(128,end)+(ratio?std::min(512,end/ratio):0);
    // Each slot owns its packed history. New selectors refresh it.
    // For a full 128-token local window the first 16 groups hold exactly
    // the recent keys, with no shared block at the history boundary.
    const bool keep=sequence && start>=127 && l.index>2 && !l.compressor && !l.iq;
    int groups=keep?16:(keys+7)/8;
    prepare<<<dim3(32+groups,n),512,0,s>>>(a,ix,undo,l.ring,l.compressed,l.index,ratio,start,n,offset);
    score_group<4,4,4><<<dim3((keys+31)/32,8,n),128,0,s>>>(a,start,ratio);
    // At full length the extra normalization work costs more than
    // the saved round trip. Retain the two launches for longer lists.
    if(joint && keys<=544){
        joint_values<<<dim3(16,2,n),256,0,s>>>(a,l.sink,start,ratio);
        return;
    }
    probabilities<<<dim3(32,n),256,0,s>>>(a,l.sink,start,ratio);
    if(keys<512)values_group<2,16><<<dim3(16,16,n),32,0,s>>>(a,start,ratio);
    else values_group<2,64><<<dim3(16,16,n),32,0,s>>>(a,start,ratio);
}
void cache(State* a,Index* ix,Undo* undo,int start,int n,const ds::Layer& l,Stream s,int offset){
    cache_impl(a,ix,undo,start,n,l,s,offset,false);
}
void cache_sequence(State* a,Index* ix,Undo* undo,int start,int n,const ds::Layer& l,Stream s,
                    int offset,bool joint){
    cache_impl(a,ix,undo,start,n,l,s,offset,true,joint);
}
}
