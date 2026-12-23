__device__ inline float discrete(float x,bool four){
    if(x==0)return x;
    float mag=fminf(fabsf(x),four?6.f:448.f);
    int power=max(four?0:-6,int(__float_as_uint(mag)>>23)-127)-(four?1:3);
    float step=__uint_as_float(W(127+power)<<23);
    return copysignf(nearbyintf(mag/step)*step,x);
}
template<bool four> __device__ inline U roundtrip(float x){
    float top=fmaxf(fabsf(x),four?6.f/512:1e-4f);
    #pragma unroll
    for(int i=four?8:16;i;i>>=1)top=fmaxf(top,__shfl_xor(top,i,32));
    float factor;
    if constexpr(four)factor=discrete(top/6.f,false);
    else{
        W bits=__float_as_uint(top*(1.f/448.f));
        factor=__uint_as_float((bits+0x7fffffu)&0xff800000u);
    }
    return narrow(discrete(x/factor,four)*factor);
}
__device__ inline float rotated(const U* p,int j,int pos,bool yarn){
    float v=widen(p[j]);
    if(j<448 || !pos)return v;
    int i=(j-448)/2;
    float freq=powf(yarn?160000.f:10000.f,-i*(1.f/32.f));
    if(yarn){
        constexpr float ratio=65536.f/(2.f*3.141592653589793f);
        float lo=floorf(32.f*logf(ratio/32.f)/logf(160000.f));
        float hi=ceilf(32.f*logf(ratio)/logf(160000.f));
        float ramp=fmaxf(0.f,fminf(1.f,(i-lo)/(hi-lo)));
        freq*=1.f-ramp+ramp/16.f;
    }
    float sine,cosine;sincosf(freq*pos,&sine,&cosine);
    return v*cosine+((j&1)?1.f:-1.f)*widen(p[j^1])*sine;
}
__global__ void key_store(State* a,U* cache,int pos,bool comp){
    int j=threadIdx.x;
    float k=widen(narrow(rotated(a->key,j,pos,comp)));
    cache[512*(pos%128)+j]=roundtrip<false>(k);
}
__global__ void compress_gemv(State* a,const U* w){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    float v=0;
    for(int k=lane;k<5120;k+=32)v+=widen(a->x[k])*widen(w[r*5120+k]);
    v=sum(v);
    if(!lane)a->raw[r]=v;
}
__global__ void pool(State* a,float* pending,int ratio,int pos){
    int i=threadIdx.x;
    if(ratio==2 && !(pos&1)){
        pending[i]=a->raw[i];pending[i+512]=a->raw[i+512];
        return;
    }
    if(ratio==1)a->latent[i]=narrow(a->raw[i]);
    else{
        float gate=sigmoid(pending[i+512]-a->raw[i+512]);
        a->latent[i]=narrow(gate*pending[i]+(1.f-gate)*a->raw[i]);
    }
}
__global__ void compressed_store(State* a,U* out,int pos,int ratio){
    int j=threadIdx.x;
    float v=widen(narrow(rotated(a->latent,j,pos+1-ratio,true)));
    out[((pos+1)/ratio-1)*512+j]=roundtrip<true>(v);
}
#include "index.inc"
__device__ inline const U* keyptr(const U* ring,const U* extra,const int* indices,int i,int offset,int nw,int base){
    return i<nw?ring+(base<0?(offset+i)%128:offset+i+128-base)*512:extra+512*(indices?indices[i-nw]:i-nw);
}
// For decode only, allow multiple independent key rows to be in flight.
// All three paths consume the values in chronological/index order.
template<int depth>
__device__ inline void weighted(const U* ring,const U* extra,const int* indices,
                               int off,int nw,int base,int n,const float* scores,
                               int t,float& v0,float& v1){
    int j=0;
    if constexpr(depth>1){
        for(;j+depth<=n;j+=depth){
            float w[depth],x[depth],y[depth];
            #pragma unroll
            for(int i=0;i<depth;i++){
                const U* k=keyptr(ring,extra,indices,j+i,off,nw,base);
                w[i]=scores[j+i];x[i]=widen(k[t]);y[i]=widen(k[t+256]);
            }
            #pragma unroll
            for(int i=0;i<depth;i++){v0+=w[i]*x[i];v1+=w[i]*y[i];}
        }
    }
    for(;j<n;j++){
        auto k=keyptr(ring,extra,indices,j,off,nw,base);
        float w=scores[j];v0+=w*widen(k[t]);v1+=w*widen(k[t+256]);
    }
}
template<int variant=0,bool draft=false> __global__ void attend(U* qb,const float* sink,const U* ring,const U* extra,const int* indices,int pos,int ratio,int base,float* tmp=nullptr,int prior=0){
    pos+=blockIdx.y;
    if(indices && ratio && (pos+1)/ratio>512)indices+=blockIdx.y*512;
    else indices=nullptr;
    __shared__ float q[512],scores[640],maxima[8];
    const int t=threadIdx.x,h=blockIdx.x,lane=t&31,wave=t>>5;
    U* p=qb+blockIdx.y*16384+h*512;
    // DSpark queries see all five query rows and the previously committed
    // window. The rotary position still advances per query.
    const int nw=draft?min(prior,128):min(pos+1,128),off=draft?0:pos+1-nw;
    const int n=nw+(draft?5:(ratio?min(512,(pos+1)/ratio):0));
    q[t]=widen(narrow(rotated(p,t,pos,ratio!=0)));
    q[t+256]=widen(narrow(rotated(p,t+256,pos,ratio!=0)));
    __syncthreads();
    float m=sink[h];
    for(int i=wave;i<n;i+=8){
        const U* k=keyptr(ring,extra,indices,i,off,nw,base);
        float d=0;
        #pragma unroll
        for(int j=lane;j<512;j+=32)d+=q[j]*widen(k[j]);
        d=sum(d)*0.04419417382415922f;
        m=fmaxf(m,d);
        if(!lane)scores[i]=d;
    }
    if(!lane)maxima[wave]=m;
    __syncthreads();
    m=maxima[lane%8];
    #pragma unroll
    for(int i=4;i;i/=2)m=fmaxf(m,__shfl_xor(m,i,32));
    float v=0;
    for(int j=t;j<n;j+=256){float w=expf(scores[j]-m);scores[j]=w;v+=w;}
    float den=total<256>(v)+expf(sink[h]-m);
    if constexpr(variant==2){
        for(int i=t;i<n;i+=256)tmp[h*641+i]=scores[i];
        if(!t)tmp[h*641+640]=den;
        return;
    }
    float v0=0,v1=0;
    weighted<variant?8:1>(ring,extra,indices,off,nw,base,n,scores,t,v0,v1);
    p[t]=narrow(v0/den);p[t+256]=narrow(v1/den);
    __syncthreads();
    float tail=widen(narrow(rotated(p,t+256,-pos,ratio!=0)));
    __syncthreads();
    p[t]=roundtrip<false>(widen(p[t]));
    p[t+256]=roundtrip<false>(tail);
}
// Split across 8 blocks per head with separate workgroups. Each
// handles two adjacent 32-coordinate scaling groups. Rotations are
// pairwise, so the entire tail is contained in one workgroup.
__global__ void decode_values(U* qb,const U* ring,const U* extra,const int* indices,
                              int pos,int ratio,const float* tmp){
    const int h=blockIdx.y,t=threadIdx.x+blockIdx.x*64;
    const int nw=min(pos+1,128),off=pos+1-nw,n=nw+(ratio?min(512,(pos+1)/ratio):0);
    U* p=qb+512*h;
    const float* scores=tmp+h*641;
    float v=0;
    int j=0;
    for(;j+16<=n;j+=16){
        float w[16],x[16];
        #pragma unroll
        for(int i=0;i<16;i++){
            const U* k=keyptr(ring,extra,indices,j+i,off,nw,-1);
            w[i]=scores[j+i];x[i]=widen(k[t]);
        }
        #pragma unroll
        for(int i=0;i<16;i++)v+=w[i]*x[i];
    }
    for(;j<n;j++)v+=scores[j]*widen(keyptr(ring,extra,indices,j,off,nw,-1)[t]);
    p[t]=narrow(v/scores[640]);
    __syncthreads();
    float out=widen(narrow(rotated(p,t,-pos,ratio!=0)));
    __syncthreads();
    p[t]=roundtrip<false>(out);
}
#include "decode_groups.inc"
#include "decode_parallel.inc"
static void cache_step(State*,const Layer&,int,Stream,int,hipEvent_t,int,int);
void attention_values(State* a,const Layer& l,int pos,Stream s,int mode,int opt,hipEvent_t marker,int wake){
    auto hint=[&](int phase){
        if(marker && wake==phase && hipEventRecord(marker,s)!=hipSuccess)
            throw std::runtime_error("attention event");
    };
    if(l.gate){
        linear(l.ngram,a->ngram,a->kvtable,s);
        engram_launch(a,l.gate,a->kvtable,1,s);
    }
    bool mix=(opt&64) && l.qa.bits==l.kv.bits && (l.qa.bits==6 || l.qa.bits==5 || l.qa.bits==mx8);
    connect(a,l.attn,a->x,s,(opt&56)|(mix?4:0));
    hint(3);
    int kind=0;
    if(mode&131072){
        int ratio=l.index<20?2:1;
        kind=(mode&262144) && l.iq && (pos+1)/ratio>512 ? 2 : 1;
    }
    input_projection(l,a,s,mode&16,mix,pos,kind);
    hint(4);
    cache_step(a,l,pos,s,mode,marker,wake,kind);
}
void attention_cache(State* a,const Layer& l,int pos,Stream s,int mode,hipEvent_t marker,int wake){
    // Grouped verification has its own query producer.
    cache_step(a,l,pos,s,mode,marker,wake,0);
}
static void cache_step(State* a,const Layer& l,int pos,Stream s,int mode,hipEvent_t marker,int wake,int extra){
    auto hint=[&](int phase){
        if(marker && wake==phase && hipEventRecord(marker,s)!=hipSuccess)
            throw std::runtime_error("cache event");
    };
    int ratio=l.index<2?0:l.index<20?2:1;
    if(!extra)key_store<<<1,512,0,s>>>(a,l.ring,pos,ratio!=0);
    if(l.compressor){
        if(!extra)compress_gemv<<<128*ratio,128,0,s>>>(a,l.compressor);
        pool<<<1,512,0,s>>>(a,l.pair,ratio,pos);
        if((pos+1)%ratio==0){
            rms<512><<<1,256,0,s>>>(a->latent,l.compress_norm);
            compressed_store<<<1,512,0,s>>>(a,l.compressed,pos,ratio);
        }
    }
    if(l.iq)index_step(a,l,pos,ratio,s,mode,extra==2);
    // Below 128 active keys the saved launch cost outweighs packing.
    int keys=std::min(pos+1,128)+(ratio?std::min(512,(pos+1)/ratio):0);
    hint(5);
    decode_attention(a,l,pos,s,keys>=128?mode:mode&511);
    hint(6);
}
void pre_attention(State* a,const Layer& l,int pos,Stream s,int mode,int opt,hipEvent_t marker,int wake){
    attention_values(a,l,pos,s,mode,opt,marker,wake);
    output_a(l,a,s,mode&16);
    linear(l.ob,a->oa,a->a,s);
}
