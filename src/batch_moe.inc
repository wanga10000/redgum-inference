__global__ void activate_batch(const U* gated,U* inner,int width,const float* lut){
    int i=blockIdx.x*256+threadIdx.x;
    gated+=blockIdx.y*2*width;
    if(i<width)inner[blockIdx.y*width+i]=narrow(lut[gated[i]]*fminf(10.f,fmaxf(-10.f,widen(gated[i+width]))));
}
void prompt_shared(Prompt p,const Layer& l,const float* lut,Stream s){
    prompt_panels(p,l.gu,p.x,p.temp,s);
    activate_batch<<<dim3(l.shared_width/256,p.n),256,0,s>>>(p.temp,p.low,l.shared_width,lut);
    prompt_panels(p,l.down,p.low,p.partial,s);
}
__global__ void route_inputs(const U* x,const int* items,U* rows){
    int i=blockIdx.x*256+threadIdx.x;
    rows[blockIdx.y*5120+i]=x[items[blockIdx.y]/6*5120+i];
}
__global__ void route_outputs(const U* y,const int* items,U* slots){
    int i=blockIdx.x*256+threadIdx.x;
    slots[items[blockIdx.y]*5120+i]=y[blockIdx.y*5120+i];
}
void projected_gate(const B*,const U*,U*,U*,int,Stream);
void prompt_expert(Prompt p,const B* w,int first,int count,const float* lut,Stream s){
    int* ids=p.items+first;
    route_inputs<<<dim3(20,count),256,0,s>>>(p.x,ids,p.query);
    if(count>256)projected_gate(w,p.query,p.weights,p.temp,count,s);
    else{
        expand_mx(w,p.weights,2304,5120,s);
        matrix_product(p.query,p.weights,p.temp,count,2304,5120,count<=64?0:count<512?1:2,s);
    }
    activate_batch<<<dim3(5,count),256,0,s>>>(p.temp,p.low,1152,lut);
    expand_mx(w+2*mx::Active::matrix,p.weights,5120,1152,s);
    matrix_product(p.low,p.weights,p.query,count,5120,1152,count<=32?0:count<128?1:3,s);
    route_outputs<<<dim3(20,count),256,0,s>>>(p.query,ids,p.scratch);
}
__global__ void accumulate_prompt(Prompt p){
    int t=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    float sum=0;
    #pragma unroll
    for(int k=0;k<6;k++)sum=fmaf(p.route[t].weights[k],widen(p.scratch[(t*6+k)*5120+i]),sum);
    p.partial[t*5120+i]=narrow(widen(narrow(sum))+widen(p.partial[t*5120+i]));
}
void prompt_sum(Prompt p,Stream s){accumulate_prompt<<<dim3(20,p.n),256,0,s>>>(p);}
void prompt_finish(Prompt p,Stream s){residual_launch(p.f,p.peer,p.partial,p.n,s);}
__global__ void copy_last(const Frame* f,State* a){
    int i=blockIdx.x*256+threadIdx.x;
    for(int j=0;j<4;j++)a->h[j][i]=f->h[j][i];
    if(i<4)a->pre[i]=f->pre[i];
}
void prompt_last(Prompt p,State* a,Stream s){copy_last<<<20,256,0,s>>>(p.f+p.n-1,a);}

