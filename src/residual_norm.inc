// Join the two attention partials, update all four residual streams
// and form the normalized router input in one workgroup. Preserve the
// 256-lane reduction tree and both intermediate BF16 rounding points.
template<int T,bool R=false> __global__ __launch_bounds__(T) void residual_norm(
    State* a,const U* peer,const float* norm){
    static_assert(T==256 || T==512 || T==1024);
    __shared__ U local[5120];
    __shared__ float partial[8];
    int t=threadIdx.x;
    float rd=0;
    if constexpr(R){
        for(int k=t;k<5120;k+=T)rd+=refusal_r[k]*widen(narrow(widen(a->a[k])+widen(peer[k])));
        rd=total<T>(rd)*refusal_s;
    }
    #pragma unroll 1
    for(int k=t;k<5120;k+=T){
        float y=widen(narrow(widen(a->a[k])+widen(peer[k])));
        if constexpr(R)y-=rd*refusal_r[k];
        float h[4];
        #pragma unroll
        for(int i=0;i<4;i++)h[i]=widen(a->h[i][k]);
        float value=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            float v=0;
            #pragma unroll
            for(int i=0;i<4;i++)v+=a->comb[i*4+j]*h[i];
            U u=narrow(v+a->post[j]*y);
            a->h[j][k]=u;
            value+=a->pre[j]*widen(u);
        }
        local[k]=narrow(value);
    }
    __syncthreads();
    if(t<256){
        float sq=0;
        #pragma unroll
        for(int j=0;j<20;j++){
            float x=widen(local[t+256*j]);
            sq+=x*x;
        }
        float p=sum(sq);
        if(!(t&31))partial[t/32]=p;
    }
    __syncthreads();
    float all=sum((t&31)<8?partial[t&31]:0.f);
    float inv=1.f/sqrtf(all/5120.f+1e-20f);
    #pragma unroll
    for(int k=t;k<5120;k+=T)a->work.x[k]=narrow(widen(local[k])*inv*norm[k]);
}
