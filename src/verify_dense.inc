// Reuse a decoded projection coefficient for several independent input
// vectors. The summation order, rounding and per-wave reduction are the
// same as for one position. Q6 uses the striped layout. Q5 stays linear.
namespace verify {
using ds::U;
using ds::W;
using ds::B;
using ds::State;
using ds::Quant;
using ds::Stream;
using ds::widen;
using ds::narrow;

template<int N,bool native=false> __device__ __forceinline__ void accumulate(float* sums,const State* a,
        unsigned offset,int k,const float (&coefs)[8]){
    using Values=U __attribute__((ext_vector_type(8)));
    #pragma unroll
    for(int t=0;t<N;t++){
        auto x=reinterpret_cast<const U*>(reinterpret_cast<const B*>(a+t)+offset);
        Values v;
        __builtin_memcpy(&v,x+k,sizeof(v));
        #pragma unroll
        for(int i=0;i<8;i++){
            // Both multiplicands in the 1214 projections are exactly
            // representable in BF16. The product fits in FP32.
            if constexpr(native)sums[t]=__builtin_fmaf(coefs[i],widen(v[i]),sums[t]);
            else sums[t]+=coefs[i]*widen(v[i]);
        }
    }
}

template<int N,int bits> inline constexpr int waves_per_group=(bits==ds::mx8 && N==2)?8:4;
template<int N,int bits> __global__ void reused(State* a,ds::OutputGroups matrices,
                          unsigned input,unsigned output,int group_step,bool logits){
    int lane=threadIdx.x%32,r=blockIdx.x*waves_per_group<N,bits>+threadIdx.x/32;
    int group=blockIdx.y;
    Quant w=matrices.w[group];
    if(r>=w.rows)return;
    input+=group*w.width*sizeof(U);
    output+=group*group_step*sizeof(U);
    float sums[N]={};
    if constexpr(bits==ds::mx8 || bits==ds::bf16_matrix || bits==ds::bf16_head){
        // Multiple adjacent loads can be in flight before the first
        // scale reaches the ALUs. Larger groups need more registers.
        constexpr int roll=bits==ds::bf16_head?(N<5?2:1):bits==ds::bf16_matrix?1:(N<=4?4:2);
        #pragma unroll roll
        for(int col=lane*8;col<w.width;col+=256){
            float coefs[8];
            ds::native_coefficients<bits>(w,r,col,coefs);
            accumulate<N,bits!=ds::bf16_matrix>(sums,a,input,col,coefs);
        }
    }else if constexpr(bits==8){
        for(int t=lane*32;t<w.width;t+=1024){
            int off=r*w.width+t;
            float d=ds::half_value(w.base[off/32]);
            #pragma unroll
            for(int g=0;g<4;g++){
                float coeffs[8];
                #pragma unroll
                for(int i=0;i<8;i++)coeffs[i]=d*float((int8_t)w.q[off+g*8+i]);
                accumulate<N>(sums,a,input,t+g*8,coeffs);
            }
        }
    }else{
        for(int t=(lane/8)*256;t<w.width;t+=1024){
            int block=(r*w.width+t)/256;
            const B* p=w.q+block*(32*bits);
            using Low=W __attribute__((ext_vector_type(4)));
            using Tail=U __attribute__((ext_vector_type(4)));
            Low lo{};Tail hi{};
            float d=ds::half_value(w.base[block]),dm=0;
            if constexpr(bits==6){
                lo=*reinterpret_cast<const Low*>(p+(lane%8)*16);
                hi=*reinterpret_cast<const Tail*>(p+128+(lane%8)*8);
            }else dm=ds::half_value(w.bias[block]);
            #pragma unroll
            for(int g=0;g<4;g++){
                int k=(lane&4)*32+32*g+8*(lane&3);
                float scale,shift=0;
                W x,y;
                if constexpr(bits==6){
                    scale=d*float((int8_t)w.sc[block*16+k/16]);
                    x=lo[g];y=hi[g];
                }else{
                    if constexpr(N==6){
                        // One 3-byte pack per half block. Each lane uses all
                        // four fields in sequence, since k/32 == (lane&4)+g.
                        int pack=6*block+3*((lane&4)/4);
                        scale=d*ds::bits6(w.sc+pack,g);
                        shift=dm*ds::bits6(w.mn+pack,g);
                    }else{
                        scale=d*ds::bits6(w.sc,block*8+k/32);
                        shift=dm*ds::bits6(w.mn,block*8+k/32);
                    }
                    auto q=p+(k/8)*5;
                    __builtin_memcpy(&x,q,4);
                    y=q[4];
                }
                float coeffs[8];
                #pragma unroll
                for(int i=0;i<8;i++)coeffs[i]=scale*float(ds::extract_code<bits>(x,y,i))-shift;
                accumulate<N>(sums,a,input,t+k,coeffs);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float v=ds::sum(sums[t]);
        if(!lane){
            if(logits)a[t].logits[r]=v;
            else reinterpret_cast<U*>(reinterpret_cast<B*>(a+t)+output)[r]=narrow(v);
        }
    }
}
#include "verify_known.inc"
// Short speculative groups reuse the same MXFP8 weights for two to
// four positions. Pass only the code and scale pointers for each matrix.
// A coefficient is consumed once per wave, while inputs are reused.
struct AttentionWeights {
    const B* code[4];
    const B* scale[4];
    int width,rows;
    unsigned from,to;
};
template<int N,bool grouped=false> __global__ void project_attention(State* a,AttentionWeights p){
    constexpr int waves=grouped?8:4;
    int lane=threadIdx.x%32,row=blockIdx.x*waves+threadIdx.x/32;
    int g=blockIdx.y;
    Quant w{p.width,p.rows,ds::mx8,p.code[g],p.scale[g],nullptr,nullptr,nullptr};
    // Keep the grouped output projection's row addresses invariant
    // through the column loop. The scale covers 32 rows and 32 columns.
    if constexpr(grouped){
        w.q+=row*w.width;
        w.sc+=(row/32)*(w.width/32);
    }
    unsigned input=p.from+g*p.width*sizeof(U);
    unsigned output=p.to+g*p.rows*sizeof(U);
    float sums[N]={};
    #pragma unroll 4
    for(int col=lane*8;col<p.width;col+=256){
        float v[8];
        if constexpr(grouped)ds::native_coefficients<ds::mx8,true>(w,0,col,v);
        ds::NativeVec x[N];
        #pragma unroll
        for(int t=0;t<N;t++){
            auto src=reinterpret_cast<const U*>(reinterpret_cast<const B*>(a+t)+input);
            __builtin_memcpy(&x[t],src+col,sizeof(x[t]));
        }
        if constexpr(!grouped)ds::native_coefficients<ds::mx8,true>(w,row,col,v);
        #pragma unroll
        for(int i=0;i<8;i++){
            #pragma unroll
            for(int t=0;t<N;t++)sums[t]=__builtin_fmaf(v[i],widen(x[t][i]),sums[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float v=ds::sum(sums[t]);
        if(!lane)reinterpret_cast<U*>(reinterpret_cast<B*>(a+t)+output)[row]=narrow(v);
    }
}

#include "selected.inc"
static bool selected_shapes=false;
void specialize(bool enable){selected_shapes=enable;row_policy(enable?3:0);}
template<int N> void project_many(State* a,const Quant* w,unsigned from,unsigned to,Stream s,
                                  int count=1,bool logits=false){
    ds::OutputGroups g{};
    if(count<1 || count>4)throw std::runtime_error("projection group count");
    for(int i=0;i<count;i++){
        if(w[i].striped!=(w[i].bits==6) || w[i].bits!=w[0].bits || w[i].rows!=w[0].rows ||
           w[i].width!=w[0].width)throw std::runtime_error("block projection layout");
        g.w[i]=w[i];
    }
    dim3 grid((w->rows+3)/4,count);
    if(w->bits==ds::mx8){
        if constexpr(N>=2 && N<=4){
            if(selected_shapes && !logits && !(w->rows%4) && (w->width==1280 || w->width==4096)){
                AttentionWeights p{{},{},w->width,w->rows,from,to};
                bool aligned=true;
                for(int i=0;i<count;i++){
                    p.code[i]=w[i].q;p.scale[i]=w[i].sc;
                    aligned&=!(reinterpret_cast<uintptr_t>(w[i].q)&7);
                }
                if constexpr(N==2){
                    if(aligned && count==4 && w->width==4096 && w->rows%8==0)
                        return project_attention<N,true><<<dim3(w->rows/8,count),256,0,s>>>(a,p);
                }
                if(aligned)return project_attention<N><<<dim3(w->rows/4,count),128,0,s>>>(a,p);
            }
        }
        constexpr int waves=waves_per_group<N,ds::mx8>;
        dim3 native_grid((w->rows+waves-1)/waves,count);
        return reused<N,ds::mx8><<<native_grid,waves*32,0,s>>>(a,g,from,to,w->rows,logits);
    }
    if(w->bits==ds::bf16_head)
        return reused<N,ds::bf16_head><<<grid,128,0,s>>>(a,g,from,to,w->rows,logits);
    if(w->bits==ds::bf16_matrix)
        return reused<N,ds::bf16_matrix><<<grid,128,0,s>>>(a,g,from,to,w->rows,logits);
    if(rows_fast<N>(a,g,count,from,to,logits,s))return;
    if constexpr(N>=2 && N<=4){
        if(selected_shapes && !logits){
            if(count==1 && w->width==1280 && w->rows==16384){
                if(w->bits==5)return known<N,5,1280,1><<<grid,128,0,s>>>(a,g,from,to,w->rows);
                if constexpr(N==4)if(w->bits==6)
                    return known<N,6,1280,1><<<grid,128,0,s>>>(a,g,from,to,w->rows);
            }
            if(w->width==4096 && ((count==1 && w->rows==5120) || (count==4 && w->rows==1024))){
                if(w->bits==6)return known<N,6,4096,4><<<grid,128,0,s>>>(a,g,from,to,w->rows);
                if constexpr(N==4)if(w->bits==5 && count==1)
                    return known<N,5,4096,1><<<grid,128,0,s>>>(a,g,from,to,w->rows);
            }
        }
    }
    if(w->bits==6)reused<N,6><<<grid,128,0,s>>>(a,g,from,to,w->rows,logits);
    else if(w->bits==5)reused<N,5><<<grid,128,0,s>>>(a,g,from,to,w->rows,logits);
    else if(w->bits==8)reused<N,8><<<grid,128,0,s>>>(a,g,from,to,w->rows,logits);
    else throw std::runtime_error("block weight encoding");
}
void parallel_linear(State* a,int n,const Quant* w,unsigned from,unsigned to,Stream s,int groups,bool logits){
    if(n==1)project_many<1>(a,w,from,to,s,groups,logits);
    else if(n==2)project_many<2>(a,w,from,to,s,groups,logits);
    else if(n==4)project_many<4>(a,w,from,to,s,groups,logits);
    else if(n==3)project_many<3>(a,w,from,to,s,groups,logits);
    else if(n==5)project_many<5>(a,w,from,to,s,groups,logits);
    else if(n==6)project_many<6>(a,w,from,to,s,groups,logits);
    else throw std::runtime_error("block size");
}
void parallel_outputs(State* a,int n,const ds::Layer& l,Stream s){
    parallel_linear(a,n,l.oa,offsetof(State,qb),offsetof(State,oa),s,4,false);
    parallel_linear(a,n,&l.ob,offsetof(State,oa),offsetof(State,a),s,1,false);
}
void parallel_head(State* a,int n,const float* weight,const Quant& w,Stream s){
    prepare_head<<<n,256,0,s>>>(a,weight);
    parallel_linear(a,n,&w,offsetof(State,x),0,s,1,true);
}
}

namespace verify {
__global__ void links_and_inputs(State* a,Quant qa,Quant kv,ds::Link link){
    a+=blockIdx.y;
    if(blockIdx.x<50){ds::link_waves(a,link);return;}
    int row=(blockIdx.x-50)*4+threadIdx.x/32;
    bool key=row>=1280;
    int i=key?row-1280:row;
    auto w=key?kv:qa;
    float v=w.bits==ds::mx8?ds::dot<ds::mx8>(w,a->x,i):w.bits==6?ds::dot<6>(w,a->x,i):ds::dot<5>(w,a->x,i);
    if(!(threadIdx.x&31))(key?a->key:a->qr)[i]=narrow(v);
}
__global__ void normalization(State* a,const float* qscale,const float* kscale,ds::Link link){
    if(blockIdx.x==2){
        if(threadIdx.x<32)ds::balance_lane<true,true>(a,link);
        return;
    }
    a+=blockIdx.y;
    U* x=blockIdx.x?a->key:a->qr;
    const float* w=blockIdx.x?kscale:qscale;
    int n=blockIdx.x?512:1280;
    float sq=0;
    for(int i=threadIdx.x;i<n;i+=256){float z=ds::widen(x[i]);sq+=z*z;}
    float inv=1.f/sqrtf(ds::total<256>(sq)/float(n)+1e-20f);
    for(int i=threadIdx.x;i<n;i+=256)x[i]=narrow(ds::widen(x[i])*inv*w[i]);
}
// Only enable before worker startup. The fused projections preserve
// the scalar expansion, accumulators and reduction tree for each row.
static bool grouped_links=false;
void specialize_links(bool enable){grouped_links=enable;}
void link_trial(State*,int,int,const ds::Layer&,int,Stream);
inline bool link_width(int n){return grouped_links && n>=2 && n<=4;}


template<int N,int R,int Roll,bool denseScales>
__global__ void gram_rows(State* __restrict__ a,Quant w,int offset){
    constexpr int K=6144;
    int lane=threadIdx.x%32,first=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*R;
    unsigned chunk=lane/8,sub=lane%8;
    using Bytes=W __attribute__((ext_vector_type(4)));
    using Tail=U __attribute__((ext_vector_type(4)));
    using X=U __attribute__((ext_vector_type(8)));
    float acc[R][N]={};
    #pragma unroll 1
    for(int block=chunk;block<K/256;block+=4){
        Bytes lo[R];Tail hi[R];float ds0[R];W pair[R]{};
        #pragma unroll
        for(int row=0;row<R;row++){
            int id=(first+row)*(K/256)+block;
            const B* p=w.q+id*192;
            lo[row]=*reinterpret_cast<const Bytes*>(p+sub*16);
            hi[row]=*reinterpret_cast<const Tail*>(p+128+sub*8);
            ds0[row]=ds::half_value(w.base[id]);
            if constexpr(denseScales){
                auto sc=w.sc+id*16+2*(sub&4);
                W u,v;
                __builtin_memcpy(&u,sc,4);
                __builtin_memcpy(&v,sc+4,4);
                pair[row]=__builtin_amdgcn_perm(v,u,sub&2?0x07050301:0x06040200);
            }
        }
        #pragma unroll Roll
        for(int g=0;g<4;g++){
            unsigned col=(lane&4)*32+32*g+8*(lane&3);
            X values[N];
            #pragma unroll
            for(int t=0;t<N;t++){
                __builtin_memcpy(&values[t],a[t].ngram+block*256+col,16);
            }
            #pragma unroll
            for(int row=0;row<R;row++){
                int id=(first+row)*(K/256)+block;
                int8_t sc=denseScales?int8_t(pair[row]>>(g*8)):int8_t(w.sc[id*16+col/16]);
                float scale=ds0[row]*float(sc);
                W x=lo[row][g],y=hi[row][g];
                #pragma unroll
                for(int j=0;j<8;j++){
                    W bits=j<4?x:(x>>24)|(y<<8);
                    int code=int(bits<<(26-(j&3)*6))>>26;
                    float q=scale*float(code);
                    #pragma unroll
                    for(int t=0;t<N;t++)acc[row][t]+=q*widen(values[t][j]);
                }
            }
        }
    }
    #pragma unroll
    for(int row=0;row<R;row++){
        #pragma unroll
        for(int t=0;t<N;t++){
            float v=ds::sum(acc[row][t]);
            if(!lane)a[t].kvtable[offset+first+row]=narrow(v);
        }
    }
}


// Read the completed, host-pinned rows on the compute stream. The
// separate copy engine can keep moving temporary expert weights.
__global__ void gram_inputs(State* a,const U* host){
    int t=blockIdx.y;
    int j=blockIdx.x*128+threadIdx.x;
    a[t].ngram[j]=host[t*12288+j];
}
void gram_load(State* a,const U* x,int n,Stream s){
    gram_inputs<<<dim3(48,n),128,0,s>>>(a,x);
}
// The two ranks receive identical input rows. Only the output rows
// are divided. Every local dot retains its original reduction order.
void gram_half(State* a,int n,Quant w,int rank,Stream s){
    if((w.bits!=ds::mx8 && (!w.striped || w.bits!=6)) || w.width!=6144 || w.rows!=25600 || unsigned(rank)>1)
        throw std::runtime_error("Engram geometry");
    int off=rank*12800;
    if(w.bits==ds::mx8){
        w.q+=off*w.width;
        w.sc+=(off/32)*(w.width/32);
        w.rows=12800;
        return parallel_linear(a,n,&w,offsetof(State,ngram),offsetof(State,kvtable)+off*sizeof(U),s,1,false);
    }
    w.q+=off*4608;
    w.sc+=off*384;
    w.base+=off*24;
    w.rows=12800;
    switch(n){
        case 2:gram_rows<2,2,4,true><<<1600,128,0,s>>>(a,w,off);break;
        case 3:gram_rows<3,4,1,true><<<800,128,0,s>>>(a,w,off);break;
        case 4:gram_rows<4,4,1,true><<<800,128,0,s>>>(a,w,off);break;
        default:throw std::runtime_error("Engram batch");
    }
}
__global__ void gram_read(State* a,const State* peer,int off){
    int i=off+blockIdx.x*128+threadIdx.x;
    a[blockIdx.y].kvtable[i]=peer[blockIdx.y].kvtable[i];
}
void gram_fetch(State* a,const State* peer,int n,int rank,Stream s){
    gram_read<<<dim3(100,n),128,0,s>>>(a,peer,(1-rank)*12800);
}

void first(State* a,int n,const ds::Layer& l,Stream s,bool ready){
    if(l.qa.bits!=l.kv.bits || (l.qa.bits!=6 && l.qa.bits!=5 && l.qa.bits!=ds::mx8))throw std::runtime_error("attention input type");
    if(l.gate){
        bool fused=link_width(n) && l.ngram.bits==6 && l.ngram.striped &&
                    l.ngram.width==6144 && l.ngram.rows==25600;
        if(!ready && l.ngram.bits==ds::mx8){
            parallel_linear(a,n,&l.ngram,offsetof(State,ngram),offsetof(State,kvtable),s,1,false);
            ready=true;
        }
        if(!ready && fused)link_trial(a,n,2,l,3,s);
        for(int t=0;t<n;t++){
            if(!ready && !fused)ds::linear(l.ngram,a[t].ngram,a[t].kvtable,s);
            ds::engram_launch(a+t,l.gate,a[t].kvtable,1,s);
        }
    }
    prepare_head<<<n,256,0,s>>>(a,l.attn.norm);
    if(link_width(n) && l.qa.width==5120 && l.kv.width==5120 && l.qa.rows==1280 &&
       l.kv.rows==512 && l.qa.striped==(l.qa.bits==6) && l.kv.striped==l.qa.striped){
        link_trial(a,n,0,l,4,s);
    }else links_and_inputs<<<dim3(498,n),128,0,s>>>(a,l.qa,l.kv,l.attn);
    normalization<<<dim3(3,n),256,0,s>>>(a,l.qr_norm,l.kv_norm,l.attn);
    parallel_linear(a,n,&l.qb,offsetof(State,qr),offsetof(State,qb),s,1,false);
}
__global__ void linked_gate(State* a,Quant w,ds::Link link){
    a+=blockIdx.y;
    if(blockIdx.x<50){ds::link_waves(a,link);return;}
    int row=(blockIdx.x-50)*4+threadIdx.x/32;
    float v=w.bits==ds::mx8?ds::dot<ds::mx8>(w,a->work.x,row):w.bits==6?ds::dot<6>(w,a->work.x,row):ds::dot<8>(w,a->work.x,row);
    if(!(threadIdx.x&31))a->gated[row]=narrow(v);
}
__global__ void gate_values(State* a,int width,const float* table,ds::Link link){
    if(!blockIdx.x){
        if(threadIdx.x<32)ds::balance_lane<true,true>(a,link);
        return;
    }
    a+=blockIdx.y;
    int i=(blockIdx.x-1)*256+threadIdx.x;
    a->inner[i]=narrow(table[a->gated[i]]*fminf(10.f,fmaxf(-10.f,ds::widen(a->gated[i+width]))));
}
void shared(State* a,int n,const ds::Layer& l,const float* table,Stream s){
    if(l.gu.bits!=6 && l.gu.bits!=8 && l.gu.bits!=ds::mx8)throw std::runtime_error("shared gate type");
    if(link_width(n) && l.gu.width==5120 && l.gu.rows==2*l.shared_width &&
       l.gu.striped==(l.gu.bits==6) && (l.shared_width==1280 || l.shared_width==1024)){
        link_trial(a,n,1,l,4,s);
    }else linked_gate<<<dim3(50+l.gu.rows/4,n),128,0,s>>>(a,l.gu,l.ffn);
    gate_values<<<dim3(l.shared_width/256+1,n),256,0,s>>>(a,l.shared_width,table,l.ffn);
    parallel_linear(a,n,&l.down,offsetof(State,inner),offsetof(State,shared),s,1,false);
}
}
