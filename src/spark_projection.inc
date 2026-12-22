// Draft only. Mode 1 retains the original scalar FMA and reduction order.
// The matrix modes change only proposal arithmetic. The target verifies
// every proposal independently. Set once before starting the rank pair.
static int projection_mode=0;
bool packed_projection(){return projection_mode==5;}
void projection(int mode){
    if(mode<0 || mode>5)throw std::runtime_error("draft projection mode");
    projection_mode=mode;
}
template<int K,int Waves>
__global__ void split_projection(const U* w,const U* x,U* y,int pitch,int step,int n,int rows,int start){
    using V8=short __attribute__((ext_vector_type(8)));
    using A8=float __attribute__((ext_vector_type(8)));
    static_assert(K%16==0);
    int wave=threadIdx.x/32,id=threadIdx.x%16,half=threadIdx.x/16%2;
    int col=blockIdx.y*rows+16*blockIdx.x+id;
    int t=start<0?id:((start+id)&127);
    A8 acc{};
    #pragma unroll 4
    for(int i=0;i<K;i+=16*Waves){
        int k=i+16*wave+8*half;
        if constexpr(K%(16*Waves)!=0)if(k>=K)continue;
        V8 a{},b;
        if(id<n)__builtin_memcpy(&a,x+t*pitch+blockIdx.y*K+k,16);
        __builtin_memcpy(&b,w+col*K+k,16);
        acc=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,b,acc);
    }
    // Only the first half of the wave holds rows 0..5.
    __shared__ float partial[Waves][6][16];
    if(!half){
        #pragma unroll
        for(int j=0;j<6;j++)partial[wave][j][id]=acc[j];
    }
    __syncthreads();
    int row=threadIdx.x/16;
    if(row<n){
        float sum=0;
        #pragma unroll
        for(int j=0;j<Waves;j++)sum+=partial[j][row][id];
        y[row*step+col]=narrow(sum);
    }
}
// Fixed five-position DSpark projections. Each wave reads one input tile
// for two adjacent output rows, retaining each dot product's FMA order.
template<int K> __global__ void dense_pair(const U* w,const U* x,U* y,int pitch,int step,int rows){
    int r=blockIdx.x*8+(threadIdx.x/32)*2,lane=threadIdx.x&31;
    int g=blockIdx.y;
    w+=(g*rows+r)*K;
    x+=g*K;
    y+=g*rows+r;
    using Vec=U __attribute__((ext_vector_type(8)));
    float acc[N][2]={};
    #pragma unroll 2
    for(int k=lane*8;k<K;k+=256){
        Vec v[2];
        #pragma unroll
        for(int m=0;m<2;m++)__builtin_memcpy(&v[m],w+k+K*m,16);
        #pragma unroll
        for(int t=0;t<N;t++){
            Vec u;
            __builtin_memcpy(&u,x+t*pitch+k,16);
            #pragma unroll
            for(int m=0;m<2;m++){
                #pragma unroll
                for(int j=0;j<8;j++)acc[t][m]=fmaf(widen(v[m][j]),widen(u[j]),acc[t][m]);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        #pragma unroll
        for(int m=0;m<2;m++){
            float v=ds::sum(acc[t][m]);
            if(!lane)y[t*step+m]=narrow(v);
        }
    }
}

// Losslessly compressed draft. Keep the lane ownership, FMA order,
// ring indexing and wave reduction identical to the BF16 kernel.
template<int K,int Batch>
__global__ void packed_dense(const U* w,const U* x,U* y,int pitch,int step,int rows,int start){
    int g=blockIdx.y,r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    auto data=reinterpret_cast<const B*>(w);
    int height=rows*gridDim.y;
    ds::Quant q{K,height,ds::mx8,data,data+height*K,nullptr,nullptr,nullptr};
    float acc[Batch]={};
    // Extra unrolling on the five-row path hurts register occupancy.
    constexpr int roll=(Batch==5 || Batch==2*N)?1:2;
    #pragma unroll roll
    for(int k=lane*8;k<K;k+=256){
        float weights[8];
        ds::native_coefficients<ds::mx8>(q,g*rows+r,k,weights);
        #pragma unroll
        for(int t=0;t<Batch;t++){
            int i=K==15360?((start+t)&127):t;
            ds::NativeVec u;
            __builtin_memcpy(&u,x+i*pitch+g*K+k,16);
            #pragma unroll
            for(int j=0;j<8;j++)acc[t]=__builtin_fmaf(weights[j],widen(u[j]),acc[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<Batch;t++){
        float v=ds::sum(acc[t]);
        if(!lane)y[t*step+g*rows+r]=narrow(v);
    }
}
template<int K,int Batch> void launch_projection(const U* w,const U* x,U* y,int rows,Stream s,
                     int groups,int pitch,int step,int n,int start){
    if(packed_projection() && (rows%32 || (start>=0)!=(K==15360)))
        throw std::runtime_error("packed draft projection shape");
    if(projection_mode>=2 && projection_mode<=4){
        if(rows%16 || n>6)throw std::runtime_error("draft projection shape");
        auto grid=dim3(rows/16,groups);
        if(projection_mode==2)split_projection<K,4><<<grid,128,0,s>>>(w,x,y,pitch,step,n,rows,start);
        if(projection_mode==3)split_projection<K,8><<<grid,256,0,s>>>(w,x,y,pitch,step,n,rows,start);
        if(projection_mode==4)split_projection<K,16><<<grid,512,0,s>>>(w,x,y,pitch,step,n,rows,start);
        return;
    }
    auto grid=dim3((rows+3)/4,groups);
    if(!projection_mode){
        dense<K,Batch><<<grid,128,0,s>>>(w,x,y,pitch,step,n,rows,start);
        return;
    }
    auto fixed=[&]<int R>(){
        if(packed_projection()){
            packed_dense<K,R><<<grid,128,0,s>>>(w,x,y,pitch,step,rows,start);
            return;
        }
        dense<K,R,true><<<grid,128,0,s>>>(w,x,y,pitch,step,R,rows,start);
    };
    if constexpr(Batch==5){
        if(n!=5)throw std::runtime_error("draft projection batch");
        // The ungrouped output B projection was faster with one row.
        if(!packed_projection() && start<0 && rows%8==0 && (K!=4096 || groups>1)){
            dense_pair<K><<<dim3(rows/8,groups),128,0,s>>>(w,x,y,pitch,step,rows);
        }else fixed.template operator()<5>();
    }else switch(n){
        case 1:fixed.template operator()<1>();break;
        case 2:fixed.template operator()<2>();break;
        case 3:fixed.template operator()<3>();break;
        case 4:fixed.template operator()<4>();break;
        case 5:fixed.template operator()<5>();break;
        case 6:fixed.template operator()<6>();break;
        default:throw std::runtime_error("draft seed batch");
    }
}
