// The same 32 queries share a set of up to 640 keys. Compute QK and
// normalized PV with wave matrix instructions, accumulating into FP32.
__global__ void rotate_queries(U* query,int start,bool comp,bool inverse){
    int i=threadIdx.x;
    auto q=query+blockIdx.y*16384+blockIdx.x*512;
    int pos=start+int(blockIdx.y);
    float x=widen(narrow(rotated(q,i,inverse?-pos:pos,comp)));
    __syncthreads();
    q[i]=inverse?roundtrip<false>(x):narrow(x);
}
struct Positions{
    int nw,offset,n,base;
    const U* ring;
    const U* extra;
    const int* ids;
    __device__ Positions(Prompt p,const U* compressed,int ratio,int t){
        int pos=p.start+t;
        int nc=ratio?(pos+1)/ratio:0;
        nw=min(pos+1-p.from,128);offset=pos+1-nw;
        n=nw+min(nc,512);base=p.start;
        ring=p.window;extra=compressed;
        ids=nc>512?p.selected+t*512:nullptr;
    }
    __device__ const U* ptr(int k)const{
        return keyptr(ring,extra,ids,k,offset,nw,base);
    }
};
__global__ void matrix_scores(Prompt p,const U* extra,int ratio,int first,float* out){
    int t=first+blockIdx.y;
    Positions keys(p,extra,ratio,t);
    int base=blockIdx.x*128+(threadIdx.x/32)*32;
    if(base>=keys.n)return;
    int h=threadIdx.x&15,part=(threadIdx.x/16)&1;
    auto q=p.query+t*16384;
    auto k0=keys.ptr(min(base+h,keys.n-1));
    auto k1=keys.ptr(min(base+h+16,keys.n-1));
    Acc8 z00{},z01{},z10{},z11{};
    #pragma unroll 4
    for(int j=0;j<512;j+=16){
        int at=j+part*8;
        M8 a=read8(q+h*512+at),b=read8(q+(h+16)*512+at);
        M8 c=read8(k0+at),d=read8(k1+at);
        z00=mma(a,c,z00);z01=mma(a,d,z01);
        z10=mma(b,c,z10);z11=mma(b,d,z11);
    }
    constexpr float scale=0.04419417382415922f;
    auto dst=out+blockIdx.y*32*640+base+h+part*8*640;
    #pragma unroll
    for(int i=0;i<8;i++){
        dst[i*640]=z00[i]*scale;
        dst[i*640+16]=z01[i]*scale;
        dst[(16+i)*640]=z10[i]*scale;
        dst[(16+i)*640+16]=z11[i]*scale;
    }
}
__global__ void normalize_scores(float* scores,U* probs,const float* sink,int start,int ratio,int from){
    int pos=start+blockIdx.y,h=blockIdx.x,t=threadIdx.x;
    int n=min(128,pos+1-from)+(ratio?min(512,(pos+1)/ratio):0);
    int offset=640*(blockIdx.y*32+h);
    float m=sink[h],v[3];
    __shared__ float maxval[8];
    #pragma unroll
    for(int k=0;k<3;k++){
        int j=k*256+t;
        v[k]=j<n?scores[offset+j]:-INFINITY;
        m=fmaxf(m,v[k]);
    }
    for(int i=16;i;i/=2)m=fmaxf(m,__shfl_xor(m,i,32));
    if(!(t%32))maxval[t/32]=m;
    __syncthreads();
    m=maxval[t%8];
    for(int i=4;i;i/=2)m=fmaxf(m,__shfl_xor(m,i,32));
    float z=0;
    #pragma unroll
    for(int k=0;k<3;k++){v[k]=expf(v[k]-m);z+=v[k];}
    float den=total<256>(z)+expf(sink[h]-m);
    #pragma unroll
    for(int k=0;k<3;k++)if(t+k*256<640)probs[offset+t+k*256]=narrow(v[k]/den);
}
template<int V> __global__ void grouped_values(Prompt p,const U* extra,int ratio,int first,const U* probs){
    int t=first+blockIdx.y;
    Positions keys(p,extra,ratio,t);
    int h=threadIdx.x&15,part=(threadIdx.x/16)&1;
    int col=((blockIdx.x*4+threadIdx.x/32)*16+h)*V;
    auto w=probs+blockIdx.y*32*640;
    Acc8 z[2][V]{};
    using Vec=U __attribute__((ext_vector_type(V)));
    for(int k=0;k<keys.n;k+=16){
        int at=k+8*part;
        M8 a=read8(w+h*640+at),b=read8(w+(16+h)*640+at),c[V]{};
        #pragma unroll
        for(int j=0;j<8;j++){
            auto key=keys.ptr(min(at+j,keys.n-1));
            auto x=*reinterpret_cast<const Vec*>(key+col);
            #pragma unroll
            for(int i=0;i<V;i++)c[i][j]=x[i];
        }
        #pragma unroll
        for(int i=0;i<V;i++){
            z[0][i]=mma(a,c[i],z[0][i]);
            z[1][i]=mma(b,c[i],z[1][i]);
        }
    }
    auto dst=p.query+t*16384+col+part*8*512;
    #pragma unroll
    for(int i=0;i<8;i++){
        Vec x,y;
        #pragma unroll
        for(int j=0;j<V;j++){
            x[j]=narrow(z[0][j][i]);y[j]=narrow(z[1][j][i]);
        }
        *reinterpret_cast<Vec*>(dst+i*512)=x;
        *reinterpret_cast<Vec*>(dst+(16+i)*512)=y;
    }
}
static void matrix_attention(Prompt p,const Layer& l,int ratio,Stream s){
    rotate_queries<<<dim3(32,p.n),512,0,s>>>(p.query,p.start,ratio>0,false);
    int stripe=p.n/2;
    float* scores=reinterpret_cast<float*>(p.scratch);
    U* probs=p.scratch+stripe*40960;
    for(int i=0;i<p.n;i+=stripe){
        int n=p.n-i<stripe?p.n-i:stripe;
        matrix_scores<<<dim3(ratio?5:1,n),128,0,s>>>(p,l.compressed,ratio,i,scores);
        normalize_scores<<<dim3(32,n),256,0,s>>>(scores,probs,l.sink,p.start+i,ratio,p.from);
        grouped_values<4><<<dim3(2,n),128,0,s>>>(p,l.compressed,ratio,i,probs);
    }
    rotate_queries<<<dim3(32,p.n),512,0,s>>>(p.query,p.start,ratio>0,true);
}

