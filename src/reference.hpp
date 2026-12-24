#pragma once
#include "engram.hpp"
#include "team.hpp"
#include <numbers>
#include <memory>

namespace flash::reference {
template<class F> void parallel(int n,F fn,int limit=8){
    int nt=std::min(limit,n);
    std::vector<std::jthread> threads;
    std::vector<std::exception_ptr> failures(nt);
    for(int t=0;t<nt;t++)threads.emplace_back([&,t]{
        try{for(int i=n*t/nt;i<n*(t+1)/nt;i++)fn(i);}
        catch(...){failures[t]=std::current_exception();}
    });
    threads.clear();
    for(auto& error:failures)if(error)std::rethrow_exception(error);
}
inline void norm(std::span<u16> x,const std::vector<float>& w){
    require(w.size()==x.size(),"RMS norm geometry");
    float sum=0;
    for(u16 v:x)sum+=expand(v)*expand(v);
    float inv=1/std::sqrt(sum/x.size()+1e-20f);
    for(size_t i=0;i<x.size();i++)x[i]=bf(expand(x[i])*inv*w[i]);
}
inline std::vector<float> f32(const Model& m,const std::string& key,size_t n){
    return plain<float>(m,key,2,n);
}
inline float sigmoid(float z){return 1.f/(1.f+std::exp(-z));}
struct Mix{
    std::array<float,4> before,after;
    float matrix[4][4];
};
struct Connection{
    std::vector<float> fn,scale,base,weight;
    Connection(const Model& m,std::string prefix,std::string sub):
        fn(f32(m,prefix+"hc_"+sub+"_fn.weight",24*4*hidden)),
        scale(f32(m,prefix+"hc_"+sub+"_scale.weight",3)),
        base(f32(m,prefix+"hc_"+sub+"_base.weight",24)),
        weight(f32(m,prefix+sub+"_norm.weight",hidden)){}
    Mix coefficients(const Streams& h)const{
        Mix out{};
        float sq=0;
        for(auto& v:h)for(u16 a:v)sq+=expand(a)*expand(a);
        float inv=1.f/std::sqrt(sq/(4*hidden)+1e-20f);
        float z[24];
        for(int j=0;j<24;j++){
            float sums[32]={};auto p=fn.data()+j*4*hidden;
            for(auto& v:h){
                for(int i=0;i<hidden;i++)sums[i%32]+=expand(v[i])*p[i];
                p+=hidden;
            }
            z[j]=sum32(sums)*inv*scale[std::min(j/4,2)]+base[j];
        }
        auto& a=out.matrix;
        constexpr float eps=1e-6f;
        for(int i=0;i<4;i++){
            out.before[i]=sigmoid(z[i])+eps;
            out.after[i]=2*sigmoid(z[i+4]);
            auto p=z+8+i*4;
            float mx=*std::max_element(p,p+4),sum=0;
            for(int k=0;k<4;k++){a[i][k]=std::exp(p[k]-mx);sum+=a[i][k];}
            for(auto& v:a[i])v=v/sum+eps;
        }
        for(int pass=0;pass<20;pass++){
            if(pass)for(auto& line:a){
                float sum=0;for(float v:line)sum+=v;
                for(auto& v:line)v/=sum+eps;
            }
            for(int k=0;k<4;k++){
                float sum=0;for(auto& line:a)sum+=line[k];
                for(auto& line:a)line[k]/=sum+eps;
            }
        }
        return out;
    }
};
struct State{
    Streams h;
    std::array<float,4> pre={1,0,0,0};
    Vector collapse(const std::vector<float>& w)const{
        Vector x;
        for(int k=0;k<hidden;k++){
            float v=0;for(int j=0;j<4;j++)v+=pre[j]*expand(h[j][k]);
            x[k]=bf(v);
        }
        norm(x,w);
        return x;
    }
    void finish(const Mix& c,const Vector& y){
        Streams next;
        for(int j=0;j<4;j++)for(int k=0;k<hidden;k++){
            float v=0;
            for(int i=0;i<4;i++)v+=c.matrix[i][j]*expand(h[i][k]);
            next[j][k]=bf(v+c.after[j]*expand(y[k]));
        }
        h=next;pre=c.before;
    }
};
// E4M3FN and E2M1, nearest with ties to even. Tiny values use the
// subnormal spacing of the format.
inline float element(float x,bool four){
    if(x==0)return x;
    float mag=std::min(std::abs(x),four?6.f:448.f);
    int power=std::max(four?0:-6,std::ilogb(mag))-(four?1:3);
    return std::copysign(std::ldexp(std::nearbyint(std::ldexp(mag,-power)),power),x);
}
inline void quantize(std::span<u16> x,bool compressed=false){
    const size_t step=compressed?16:32;
    require(x.size()%step==0,"quantization group");
    for(size_t at=0;at<x.size();at+=step){
        float maxv=compressed?6.f/512:1.e-4f;
        for(auto q:x.subspan(at,step))maxv=std::max(maxv,std::abs(expand(q)));
        float scale;
        if(compressed)scale=element(maxv/6.f,false);
        else{
            float r=maxv*(1.f/448.f);
            scale=std::ldexp(1.f,std::ilogb(r));
            if(scale<r)scale*=2;
        }
        for(auto& q:x.subspan(at,step))q=bf(scale*element(expand(q)/scale,compressed));
    }
}
inline void rotate(u16* head,int pos,bool compressed){
    if(!pos)return;
    double base=compressed?160000.:10000.;
    auto axis=[=](double r){return 32*std::log(65536/(r*2*std::numbers::pi))/std::log(base);};
    double lo=std::floor(axis(32)),hi=std::ceil(axis(1));
    for(int i=0;i<32;i++){
        double ramp=compressed?std::clamp((i-lo)/(hi-lo),0.,1.):0.;
        double a=pos*std::pow(base,-i/32.)*(1-ramp+ramp/16);
        float c=std::cos(a),s=std::sin(a);
        auto p=head+448+2*i;
        float x=expand(p[0]),y=expand(p[1]);
        p[0]=bf(x*c-y*s);p[1]=bf(x*s+y*c);
    }
}
using Key=std::array<u16,512>;
using Keys=std::vector<Key>;
inline void linear(const Matrix& w,std::span<const u16> x,std::span<u16> y){
    require(size_t(w.width)==x.size() && size_t(w.rows)==y.size(),"linear shape");
    parallel(w.rows,[&](int i){y[i]=bf(w.dot_row(i,x.data(),0,w.width));});
}
inline Keys compress(const Model& m,std::string p,int ratio,const std::vector<Vector>& x){
    const int n=x.size()/ratio;
    Keys result(n);
    if(!n)return result;
    auto weights=plain<u16>(m,p+(ratio==1?"attn_compressor_kv.weight":"attn_compressor_kvg.weight"),3,ratio*512*hidden);
    auto normw=f32(m,p+"attn_compressor_norm.weight",512);
    for(int i=0;i<n;i++){
        auto& key=result[i];
        parallel(512,[&](int r){
            auto compute=[&](int index,int channel){
                float v[32]={};
                const auto* w=weights.data()+channel*hidden;
                for(int k=0;k<hidden;k++)v[k%32]+=expand(w[k])*expand(x[index][k]);
                return sum32(v);
            };
            if(ratio==1)key[r]=bf(compute(i,r));
            else{
                float alpha=sigmoid(compute(i*2,r+512)-compute(i*2+1,r+512));
                key[r]=bf(alpha*compute(2*i,r)+(1-alpha)*compute(2*i+1,r));
            }
        });
        norm(key,normw);
        rotate(key.data(),i*ratio,true);
        quantize(key,true);
    }
    return result;
}
struct Attention{
    Matrix qa,qb,kv,ob;
    std::vector<Matrix> oa;
    std::vector<float> qnorm,knorm,sink;
    int ratio;
    Attention(const Model& m,std::string p,int l):
        qa(m,p+"attn_q_a.weight"),qb(m,p+"attn_q_b.weight"),kv(m,p+"attn_kv.weight"),
        ob(m,p+"attn_output_b.weight"),qnorm(f32(m,p+"attn_q_a_norm.weight",1280)),
        knorm(f32(m,p+"attn_kv_a_norm.weight",512)),sink(f32(m,p+"attn_sinks.weight",64)),
        ratio(l<2?0:l<20?2:1){
        for(int j=0;j<8;j++)oa.emplace_back(m,p+"attn_output_a.g"+std::to_string(j)+".weight");
        require(ob.width==8192 && ob.rows==hidden,"output shape");
    }
    Vector forward(const Vector& x,int pos,Keys& window,const Keys& extra){
        std::array<u16,1280> low;
        std::array<u16,32768> query;
        linear(qa,x,low);norm(low,qnorm);linear(qb,low,query);
        Key key;
        linear(kv,x,key);norm(key,knorm);rotate(key.data(),pos,ratio!=0);quantize(key);
        window.push_back(key);
        int nc=ratio?(pos+1)/ratio:0;
        require(nc<=512 && nc<=int(extra.size()),"short-reference compressed position limit");
        const int begin=std::max(0,pos-127),nw=pos+1-begin;
        auto at=[&](int i)->const Key&{return i<nw?window[begin+i]:extra[i-nw];};
        parallel(64,[&](int head){
            auto q=query.data()+head*512;
            rotate(q,pos,ratio!=0);
            float scores[640],mx=sink[head];
            for(int i=0;i<nw+nc;i++){
                float dots[32]={};
                auto& k=at(i);
                for(int j=0;j<512;j++)dots[j%32]+=expand(q[j])*expand(k[j]);
                scores[i]=sum32(dots)/std::sqrt(512.f);
                mx=std::max(mx,scores[i]);
            }
            float den=std::exp(sink[head]-mx);
            for(int i=0;i<nw+nc;i++){scores[i]=std::exp(scores[i]-mx);den+=scores[i];}
            for(int j=0;j<512;j++){
                float v=0;
                for(int i=0;i<nw+nc;i++)v+=scores[i]*expand(at(i)[j]);
                q[j]=bf(v/den);
            }
            rotate(q,-pos,ratio!=0);
        });
        quantize(query);
        std::array<u16,8192> mix;
        for(int i=0;i<8;i++)linear(oa[i],std::span(query).subspan(i*4096,4096),std::span(mix).subspan(i*1024,1024));
        Vector y;
        parallel(hidden,[&](int i){
            float a=expand(bf(ob.dot_row(i,mix.data(),0,4096)));
            float b=expand(bf(ob.dot_row(i,mix.data()+4096,4096,4096)));
            y[i]=bf(a+b);
        });
        return y;
    }
};
}
