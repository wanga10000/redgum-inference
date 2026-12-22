#pragma once
#include "draft.hpp"
#include "spark_pack.hpp"
#include "draft_mirror.hpp"
#include "spark_gpu.h"
#include "wanga.hpp"
#include "resident.hpp"
#include "verify_device.hpp"

namespace flash::spark {
class Engine {
    Runner& run;
    Vector* embeds=nullptr;
    int* result=nullptr;
    static constexpr size_t per_expert=3*matrix_bytes;
    // Each rank receives a contiguous group of q/o heads, half the
    // shared channels, and the corresponding half of every routed expert.
    void install(const Layout& m,int r){
        Card& c=*run.c[r];c.select();
        auto& d=gpu[r];
        auto old=c.bytes;
        auto f=[&](std::string name,int n,int k=0){
            auto z=m.read<float>(name,n,k);
            return c.upload(z.data(),z.size());
        };
        auto matrix=[&](const u16* data,size_t size,int k){
            if(!spark_gpu::packed_projection())return c.upload(data,size);
            auto packed=pack_projection({data,size},k);
            return reinterpret_cast<u16*>(c.upload(packed.data(),packed.size()));
        };
        auto b=[&](std::string name,int n,int k,int split=0){
            auto z=m.read<u16>(name,n,k);
            if(split==1)return matrix(z.data()+r*z.size()/2,z.size()/2,k);
            if(split==2){
                for(int j=0;j<n;j++)std::memmove(z.data()+j*k/2,z.data()+j*k+r*k/2,k);
                return matrix(z.data(),z.size()/2,k/2);
            }
            if(split==3){
                // Preserve gate then up order in each half.
                auto size=z.size()/4;
                std::memmove(z.data(),z.data()+r*size,2*size);
                std::memmove(z.data()+size,z.data()+(2+r)*size,2*size);
                return matrix(z.data(),size*2,k);
            }
            if(name.starts_with("dspark.markov_"))return c.upload(z.data(),z.size());
            return matrix(z.data(),z.size(),k);
        };
        require(!c.taps && !c.trial_taps,"draft already installed");
        c.taps=c.allocate<u16>(window*3*hidden);
        c.trial_taps=c.allocate<u16>(6*3*hidden);
        const int contexts=wanga::speed(5)?2:1;
        d.a=c.allocate<ds::State>(contexts*width);
        d.context=c.allocate<u16>(6*hidden);
        d.keys=c.allocate<u16>(6*512);
        d.query=c.allocate<u16>(contexts*width*16384);
        d.table=device_lut(c.hot.get());
        d.norm=f("dspark.enc.output_norm.weight",hidden);
        d.outnorm=f("dspark.output_norm.weight",hidden);
        d.main=b("dspark.fc.weight",hidden,3*hidden);
        if(!r){
            d.prev=b("dspark.markov_w1.weight",vocab,markov);
            d.next=b("dspark.markov_w2.weight",vocab,markov);
            const int outputs=std::max<int>(width,2*spark_gpu::pair_rows);
            d.scores=c.allocate<float>(outputs*vocab);
            d.path=c.allocate<int>(outputs);
            d.margin=c.allocate<float>(outputs);
            margins=c.pinned<float>(outputs);
            result=c.pinned<int>(outputs);
            embeds=c.pinned<Vector>(3);
            run.embed.copy(noise,embeds[1].data());
        }
        for(int i=0;i<stages;i++){
            auto& l=d.l[i];
            auto p="blk."+std::to_string(i+40)+".";
            auto link=[&](std::string name){
                auto q=p+"hc_"+name;
                return ds::Link{f(q+"_fn.weight",24,4*hidden),f(q+"_scale.weight",3),
                                f(q+"_base.weight",24),f(p+name+"_norm.weight",hidden)};
            };
            l.attn=link("attn");l.ffn=link("ffn");
            l.qa=b(p+"attn_q_a.weight",1280,hidden);
            l.qb=b(p+"attn_q_b.weight",32768,1280,1);
            l.kv=b(p+"attn_kv.weight",512,hidden);
            l.qr_norm=f(p+"attn_q_a_norm.weight",1280);
            l.kv_norm=f(p+"attn_kv_a_norm.weight",512);
            l.sink=f(p+"attn_sinks.weight",64)+r*32;
            std::vector<u16> oa(4*1024*4096);
            for(int g=0;g<4;g++){
                auto z=m.read<u16>(p+"attn_output_a.g"+std::to_string(4*r+g)+".weight",1024,4096);
                std::copy(z.begin(),z.end(),oa.data()+g*z.size());
            }
            l.oa=matrix(oa.data(),oa.size(),4096);
            l.ob=b(p+"attn_output_b.weight",hidden,8192,2);
            l.router=f(p+"glm_router.weight",count,hidden);
            l.bias=f(p+"glm_router.correction",count);
            l.gu=b(p+"ffn_gate_up_shexp.weight",4*mid,hidden,3);
            l.down=b(p+"ffn_down_shexp.weight",hidden,2*mid,2);
            l.cache=c.allocate<u16>((window+width)*512);
        }
        size_t dense=c.bytes-old;
        slots[r]=c.allocate<u8>(stages*count*per_expert);
        for(int i=0;i<stages;i++)d.l[i].weights=slots[r]+i*count*per_expert;
        printf("draft rank=%d dense_plus_scratch=%zu expert_bytes=%zu total=%.3f GiB\n",r,dense,
            stages*count*per_expert,(c.bytes-old)/double(GiB));
    }
public:
    spark_gpu::Device gpu[2]{};
    float* margins=nullptr;
    int grouped=0; // bit 0 batches residuals, bit 1 batches initial rows
    void join_stage(int r,ds::Stream stream){
        if(grouped&1)verify::join(gpu[r].a,gpu[1-r].a,width,stream);
        else for(int i=0;i<width;i++)ds::finish_experts(gpu[r].a+i,gpu[1-r].a[i].ffn,stream);
    }
    int walk_mode=0;
    float walk_threshold=0;
    u8* slots[2]{};
    std::unique_ptr<Mirror> mirror;
    Engine(Runner& r,const Layout& m,bool loan=false):run(r){
        if(loan)mirror=std::make_unique<Mirror>();
        Guard guard;
        for(int i=0;i<2;i++){guard.check();guard.throttle();install(m,i);}
        m.model.release_cache();
        Direct reader(m.model,4);
        std::vector<u8> buf[2];
        for(auto& b:buf)b.resize(4*per_expert);
        for(int j=0;j<stages*count;j+=4){
            if(j%32==0){guard.check();guard.throttle();}
            reference::parallel(4,[&](int k){
                auto raw=reader.read(k,40+j/count,(j+k)%count);
                for(int t=0;t<2;t++)pack_rank<false>(raw,t,buf[t].data()+k*per_expert);
            });
            if(mirror)for(int t=0;t<2;t++)mirror->check(t,j*per_expert,buf[t].data(),buf[t].size());
            run.both([&](int t){
                auto& c=*run.c[t];c.select();
                c.put(slots[t]+j*per_expert,buf[t].data(),buf[t].size());
            });
        }
        if(mirror)mirror->seal();
    }
    void seed(int pos,int n){
        require(pos>=0 && n>0 && n<=128 && pos+n<=int(run.tokens.size()) &&
                pos>=int(run.tokens.size())-128,"draft seed bounds");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            for(int i=0;i<n;i+=6)spark_gpu::seed(gpu[r],c.taps,pos+i,std::min(6,n-i),c.stream);
        },false);
    }
    // Draft for two contexts in one batch, with the same arithmetic as two
    // propose() calls. Returns three tokens each. Gaps are in margins.
    struct Context {int anchor,pos;u16* cache[2][stages];};
    bool pairs()const{return wanga::speed(5) && walk_mode==5 && grouped==3 && spark_gpu::packed_projection();}
    const int* propose_pair(const Context (&in)[2]){
        constexpr int rows=spark_gpu::pair_rows;
        const int anchors[2]={in[0].anchor,in[1].anchor},at[2]={in[0].pos,in[1].pos};
        for(int i=0;i<2;i++){
            require(anchors[i]>=0 && anchors[i]<vocab && at[i]>0 && at[i]+width<=flash256::capacity,"paired draft boundary");
            run.embed.copy(anchors[i],embeds[2*i].data()); // embeds[1] holds the noise token
        }
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            for(int i=0;i<2;i++){
                auto a=gpu[r].a+i*width;
                c.put(a[0].x,embeds[2*i].data(),hidden);
                c.put(a[1].x,embeds[1].data(),hidden);
                spark_gpu::start_group(a,c.stream);
            }
        },false);
        for(int stage=0;stage<stages;stage++){
            run.watch.layer.store(40+stage,std::memory_order_relaxed);
            run.watch.main.set("draft_attention");
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                if(stage){
                    c.await_peer(*run.c[1-r],1);
                    verify::join(gpu[r].a,gpu[1-r].a,2*width,c.stream);
                }
                u16* caches[2]={in[0].cache[r][stage],in[1].cache[r][stage]};
                spark_gpu::attention_pair(gpu[r],stage,at,caches,c.stream);
                c.announce(0);
            },false);
            run.watch.main.set("draft_experts");
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                c.await_peer(*run.c[1-r],0);
                spark_gpu::experts_pair(gpu[r],stage,gpu[1-r].a,c.stream,stage==stages-1?rows:width);
                c.announce(1);
            },false);
        }
        run.watch.main.set("draft_head");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            c.await_peer(*run.c[1-r],1);
            for(int i=0;i<2;i++)verify::join(gpu[r].a+i*width,gpu[1-r].a+i*width,rows,c.stream);
            // The peer reads these partials in its own join. Order the move after it.
            c.announce(0);
        },false);
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            c.await_peer(*run.c[1-r],0);
            spark_gpu::compact_pair(gpu[r].a,c.stream);
            verify::parallel_head(gpu[r].a,2*rows,gpu[r].outnorm,c.lmhead,c.stream);
            c.announce(1);
        },false);
        auto& c=*run.c[0];c.select();
        c.await_peer(*run.c[1],1);
        spark_gpu::walk_pair(gpu[0],gpu[1].a,anchors,c.stream,walk_threshold);
        c.get(result,gpu[0].path,2*rows);c.get(margins,gpu[0].margin,2*rows);c.sync();
        for(int j=0;j<2*rows;j++)
            require(result[j]>=0 && result[j]<vocab && std::isfinite(margins[j]) && margins[j]>=0,"paired draft");
        return result;
    }
    std::array<int,width> propose(int anchor){
        int pos=run.tokens.size();
        require(anchor>=0 && anchor<vocab && pos>0 && pos+width<=flash256::capacity,"draft boundary");
        run.embed.copy(anchor,embeds[0].data());
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            if(grouped&2){
                c.put(gpu[r].a[0].x,embeds[0].data(),hidden);
                c.put(gpu[r].a[1].x,embeds[1].data(),hidden);
                spark_gpu::start_group(gpu[r].a,c.stream);
            }else for(int t=0;t<width;t++){
                auto a=gpu[r].a+t;
                c.put(a->x,embeds[t!=0].data(),hidden);
                ds::begin(a,c.stream);
            }
        },false);
        for(int stage=0;stage<stages;stage++){
            run.watch.layer.store(40+stage,std::memory_order_relaxed);
            run.watch.main.set("draft_attention");
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                if(stage){
                    c.await_peer(*run.c[1-r],1);
                    join_stage(r,c.stream);
                }
                spark_gpu::attention(gpu[r],stage,pos,c.stream);
                c.announce(0);
            },false);
            run.watch.main.set("draft_experts");
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                c.await_peer(*run.c[1-r],0);
                spark_gpu::experts(gpu[r],stage,gpu[1-r].a,c.stream,grouped&1);
                c.announce(1);
            },false);
        }
        run.watch.main.set("draft_head");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            c.await_peer(*run.c[1-r],1);
            join_stage(r,c.stream);
            verify::parallel_head(gpu[r].a,width,gpu[r].outnorm,c.lmhead,c.stream);
            c.announce(0);
        },false);
        auto& c=*run.c[0];c.select();
        c.await_peer(*run.c[1],0);
        run.watch.main.set("draft_walk");
        if(walk_mode)spark_gpu::test_walk(gpu[0],gpu[1].a,anchor,c.stream,walk_mode,walk_threshold);
        else spark_gpu::walk(gpu[0],gpu[1].a,anchor,c.stream);
        run.watch.main.set("draft_readback");
        c.get(result,gpu[0].path,width);c.get(margins,gpu[0].margin,width);c.sync();
        std::array<int,width> ids;
        std::copy_n(result,width,ids.data());
        for(int id:ids)require(id>=0 && id<vocab,"draft id range");
        return ids;
    }
};
}
