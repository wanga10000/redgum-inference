using M8=short __attribute__((ext_vector_type(8)));
using Acc8=float __attribute__((ext_vector_type(8)));
__device__ inline M8 read8(const U* x){return *reinterpret_cast<const M8*>(x);}
__device__ inline Acc8 mma(M8 a,M8 b,Acc8 c){
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,b,c);
}
// WANGA_SPEED_8: after layer 20, keep[] lists the 2,048 chosen blocks in
// increasing order instead of one bit per block. The last block may be
// partly filled. It is missing only if 2,048 others also score +inf.
__device__ inline int compact_pos(const int* keep,int i){return keep[i>>3]*8+(i&7);}
__device__ inline int compact_count(const int* keep,int n){return min(16384,n-(keep[2047]-2047)*8);}
// One wave compares 32 heads with 32 index keys. Each subgroup of
// 16 lanes owns the same eight positions. Preserve head-reduction order.
template<bool separate=false,bool compact=false> __global__ void score_matrix(Prompt p,const U* keys,int first,int ratio,int layer){
    int t=first+blockIdx.y,n=(p.start+t+1)/ratio;
    const U* q=separate?p.idx[t].q:p.temp+t*4096;
    const int* filter=separate?p.idx[t].keep:p.keep+t*flash256::mask_words;
    int base=blockIdx.x*128+(threadIdx.x/32)*32;
    if constexpr(compact)n=compact_count(filter,n);
    if(n<=512 || base>=n)return;
    int id=threadIdx.x&15,half=(threadIdx.x>>4)&1;
    Acc8 result[2][2]{};
    #pragma unroll
    for(int k=0;k<128;k+=16){
        M8 a[2],b[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int pos=base+16*j+id;
            int key=compact?compact_pos(filter,pos):pos;
            a[j]=pos<n?read8(keys+key*128+k+half*8):M8{};
            b[j]=read8(q+(16*j+id)*128+k+half*8);
        }
        #pragma unroll
        for(int i=0;i<2;i++){
            #pragma unroll
            for(int j=0;j<2;j++)result[i][j]=mma(a[i],b[j],result[i][j]);
        }
    }
    const U* weights=separate?p.idx[t].weight:p.scratch+t*32;
    float w0=widen(weights[id]),w1=widen(weights[id+16]);
    #pragma unroll
    for(int i=0;i<2;i++){
        int pos=base+16*i+8*half;
        bool valid=compact || layer<=20 || n<=16384 || pos>=n || (filter[pos/64] & (1<<((pos/8)&7)));
        #pragma unroll
        for(int j=0;j<8;j++){
            float v=fmaxf(0.f,widen(narrow(result[i][0][j])))*w0+
                    fmaxf(0.f,widen(narrow(result[i][1][j])))*w1;
            #pragma unroll
            for(int b=8;b;b>>=1)v+=__shfl_xor(v,b,32);
            if(!id && pos+j<n)(compact?p.idx[blockIdx.y].blocks:p.idx[blockIdx.y].scores)[pos+j]=valid?v:-INFINITY;
        }
    }
}

