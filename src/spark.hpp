#pragma once
#include "draft.hpp"
#include "spark_pack.hpp"
#include "draft_mirror.hpp"
#include "spark_gpu.h"
#include "draft_shortlist.hpp"
#include "resident.hpp"
#include "verify_device.hpp"
#include <string_view>

namespace flash::spark {
using Shortlist=DraftShortlist<spark_gpu::draft_rows>;
// Use one switch for the scheduler and the allocation of pair scratch.
// An explicit batch size or the manual opt-out retains the serial layout.
inline bool paired_drafts_enabled(){
    auto rows=std::getenv("REDGUM_BATCH_ROWS");
    return enabled_option("REDGUM_CONCURRENT") && (!rows || std::string_view(rows)=="0") &&
        (!std::getenv("REDGUM_PAIRED_DRAFT") || enabled_option("REDGUM_PAIRED_DRAFT"));
}
class Engine {
    Runner& run;
    const bool paired=paired_drafts_enabled();
    Vector* embeds=nullptr;
    int* result=nullptr;
    float* peaks=nullptr;
    int* indices=nullptr;
    uint64_t generation=0;
    u16* staged[2]{};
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
        // A pair shares the synchronous draft scratch. Each request
        // keeps its own ring. The serial worker retains its old footprint.
        int rows=paired?2*width:width;
        d.a=c.allocate<ds::State>(rows);
        d.indices=c.allocate<int>(2*spark_gpu::draft_rows);
        if(!r)indices=c.pinned<int>(2*spark_gpu::draft_rows);
        // Keep each rank's partial projection alive while its peer reads it.
        d.context=c.allocate<u16>(6*hidden);
        if(spark_gpu::packed_projection())d.partial=c.allocate<u16>(6*hidden/2);
        d.keys=c.allocate<u16>(6*512);
        if(spark_gpu::packed_projection() && !enabled_option("REDGUM_NO_DRAFT_OVERLAP"))
            staged[r]=c.allocate<u16>(stages*window*512);
        d.query=c.allocate<u16>(rows*16384);
        d.table=device_lut(c.hot.get());
        d.norm=f("dspark.enc.output_norm.weight",hidden);
        d.outnorm=f("dspark.output_norm.weight",hidden);
        d.main=b("dspark.fc.weight",hidden,3*hidden,spark_gpu::packed_projection()?1:0);
        if(!r){
            d.prev=b("dspark.markov_w1.weight",vocab,markov);
            d.next=b("dspark.markov_w2.weight",vocab,markov);
            d.scores=c.allocate<float>(width*vocab);
            d.path=c.allocate<int>(width);
            d.margin=c.allocate<float>(width);
            margins=c.pinned<float>(width);
            peaks=c.pinned<float>(width*peak_size);
            result=c.pinned<int>(width);
            embeds=c.pinned<Vector>(paired?3:2);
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
        slots[r]=c.allocate<u8>(stages*count*per_expert,false);
        for(int i=0;i<stages;i++)d.l[i].weights=slots[r]+i*count*per_expert;
        printf("draft rank=%d dense_plus_scratch=%zu expert_bytes=%zu total=%.3f GiB\n",r,dense,
            stages*count*per_expert,(c.bytes-old)/double(GiB));
    }
public:
    spark_gpu::Device gpu[2]{};
    float* margins=nullptr;
    int grouped=0; // bit 0 batches residuals, bit 1 batches initial rows
    void join_stage(int r,ds::Stream stream){
        if(grouped&1)verify::join(gpu[r].a,gpu[1-r].a,width,stream,false);
        else for(int i=0;i<width;i++)ds::finish_experts(gpu[r].a+i,gpu[1-r].a[i].ffn,stream,false);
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
    // The verifier has finished both ranks and keeps its trial means
    // contiguous. Overlap projection with CPU sampling. A discarded row
    // must never overwrite an earlier key, including after a ring wrap.
    bool can_stage()const{return staged[0] && staged[1];}
    void stage_keys(int pos,int n){
        require(can_stage() && pos>=0 && n>0 && n<=6 &&
                pos+n==int(run.tokens.size()),"draft key bounds");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            spark_gpu::project_seed(gpu[r],c.trial_taps,0,n,c.stream);
            c.announce(0);
        },false);
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            c.await_peer(*run.c[1-r],0);
            auto trial=gpu[r];
            for(int j=0;j<stages;j++)trial.l[j].cache=staged[r]+j*window*512;
            spark_gpu::finish_seed(trial,gpu[0].partial,gpu[1].partial,pos,n,c.stream);
        },false);
    }
    // Use the sequence's current rings. BlockTrial::keep synchronizes
    // both streams before any scratch or sequence binding can be reused.
    void commit_keys(int pos,int keep){
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            spark_gpu::publish_next(gpu[r],staged[r],pos,keep,c.stream);
        },false);
    }
    void seed(int pos,int n){
        require(pos>=0 && n>0 && n<=128 && pos+n<=int(run.tokens.size()) &&
                pos>=int(run.tokens.size())-128,"draft seed bounds");
        // The native draft shards the encoder by output row. Each wave
        // still computes an entire dot product. Exchange the two halves
        // before normalizing, then fence both readers before scratch reuse.
        const bool split=spark_gpu::packed_projection();
        for(int i=0;i<n;i+=6){
            int count=std::min(6,n-i);
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                if(split && i)c.await_peer(*run.c[1-r],1);
                spark_gpu::project_seed(gpu[r],c.taps,pos+i,count,c.stream);
                if(split)c.announce(0);
            },false);
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                if(split)c.await_peer(*run.c[1-r],0);
                spark_gpu::finish_seed(gpu[r],gpu[0].partial,gpu[1].partial,pos+i,count,c.stream);
                if(split)c.announce(1);
            },false);
        }
        if(split)run.both([&](int r){run.c[r]->await_peer(*run.c[1-r],1);},false);
    }
    // Two independent input descriptors. State that outlives the current
    // draft is always owned by a particular slot.
    struct PairInput {
        int token=-1;
        spark_gpu::History rank[2]{};
    };
    bool can_batch()const{
        return paired && grouped==3 && walk_mode==spark_gpu::peak_walk &&
               spark_gpu::packed_projection();
    }
    static constexpr int pair_width=2;
    void propose_two(const PairInput (&in)[2],int (&dst)[2*pair_width],float (&gaps)[2*pair_width]){
        constexpr int n=pair_width;
        static_assert(width==5 && stages==3 && 2*n<=width);
        require(can_batch(),"combined draft settings");
        for(int i=0;i<2;i++){
            int p=in[i].rank[0].at;
            require(in[i].token>=0 && in[i].token<vocab && p>0 && p+width<=flash256::capacity &&
                    in[i].rank[1].at==p,"combined input");
            run.embed.copy(in[i].token,embeds[i?2:0].data());
        }
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            for(int i=0;i<2;i++){
                auto* a=gpu[r].a+width*i;
                c.put(a[0].x,embeds[i?2:0].data(),hidden);
                c.put(a[1].x,embeds[1].data(),hidden);
                spark_gpu::start_group(a,c.stream);
            }
        },false);
        for(int l=0;l<stages;l++){
            run.watch.layer.store(40+l,std::memory_order_relaxed);
            run.watch.main.set("twin_attention");
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                if(l){
                    c.await_peer(*run.c[1-r],1);
                    verify::join(gpu[r].a,gpu[1-r].a,2*width,c.stream,false);
                }
                spark_gpu::twin_attention(gpu[r],l,in[0].rank[r],in[1].rank[r],c.stream);
                c.announce(0);
            },false);
            run.watch.main.set("twin_experts");
            run.both([&](int r){
                auto& c=*run.c[r];c.select();
                c.await_peer(*run.c[1-r],0);
                spark_gpu::twin_ffn(gpu[r],gpu[1-r].a,l,l+1==stages?n:width,c.stream);
                c.announce(1);
            },false);
        }
        run.watch.main.set("twin_head");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            c.await_peer(*run.c[1-r],1);
            spark_gpu::twin_head(gpu[r],gpu[1-r].a,c.lmhead,n,c.stream);
            c.announce(0);
        },false);
        auto& c=*run.c[0];c.select();
        c.await_peer(*run.c[1],0);
        // The two independent walks consume distinct compressed rows and
        // keep separate anchors, paths and confidence margins.
        run.watch.main.set("twin_walk");
        spark_gpu::twin_paths(gpu[0],gpu[1].a,in[0].token,in[1].token,n,c.stream,walk_threshold);
        c.get(result,gpu[0].path,2*n);c.get(margins,gpu[0].margin,2*n);c.sync();
        for(int i=0;i<2*n;i++){
            require(result[i]>=0 && result[i]<vocab && std::isfinite(margins[i]) && margins[i]>=0,
                    "invalid combined proposal");
            dst[i]=result[i];gaps[i]=margins[i];
        }
    }
    static constexpr int peak_size=3*spark_gpu::peak_blocks;
    std::span<const float> peak_rows(int n=1)const{return {peaks,size_t(n)*peak_size};}
    std::array<int,width> propose(int anchor){
        return propose(anchor,0,[]()->Shortlist*{return nullptr;});
    }
    template<class Prepare> std::array<int,width> propose(int anchor,int peak_count,Prepare prepare){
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
        // The GPU is busy with the draft trunk. Use the host to update
        // this request's proposal list before scheduling its output head.
        auto* list=prepare();
        bool send=list && list->stage(indices,generation);
        run.watch.main.set("draft_head");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            c.await_peer(*run.c[1-r],1);
            join_stage(r,c.stream);
            if(send)c.put(gpu[r].indices,indices,2*spark_gpu::draft_rows);
            if(list)spark_gpu::indexed_head(gpu[r],c.lmhead,r,c.stream);
            else verify::parallel_head(gpu[r].a,width,gpu[r].outnorm,c.lmhead,c.stream);
            c.announce(0);
        },false);
        auto& c=*run.c[0];c.select();
        c.await_peer(*run.c[1],0);
        run.watch.main.set("draft_walk");
        if(list)spark_gpu::indexed_walk(gpu[0],gpu[1].a,anchor,c.stream,walk_threshold);
        else if(walk_mode)spark_gpu::test_walk(gpu[0],gpu[1].a,anchor,c.stream,walk_mode,walk_threshold);
        else spark_gpu::walk(gpu[0],gpu[1].a,anchor,c.stream);
        run.watch.main.set("draft_readback");
        // Later steps have their own scratch. Queue this small read with
        // the existing path/margin copies, before their one stream sync.
        require(peak_count>=0 && peak_count<=width,"draft reduction count");
        if(walk_mode==spark_gpu::peak_walk)
            for(int i=0;i<peak_count;i++)c.get(peaks+i*peak_size,gpu[0].a[i].raw,peak_size);
        c.get(result,gpu[0].path,width);c.get(margins,gpu[0].margin,width);c.sync();
        std::array<int,width> ids;
        std::copy_n(result,width,ids.data());
        for(int id:ids)require(id>=0 && id<vocab,"draft id range");
        return ids;
    }
};
}
