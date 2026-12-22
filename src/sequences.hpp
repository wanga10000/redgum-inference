#pragma once
#include "known_rows.hpp"
#include <random>

namespace flash {

// Only the coordinator switches contexts, between completed prompt chunks
// or committed verifier groups. Both ranks always refer to the same job.
// Dense weights, expert placement, arena scratch and rank threads are shared.
class Sequences {
    struct Plane {
        u16* key;
        u16* rows;
    };
    struct Local {
        u16 *ring[layers],*taps,*draft[3];
        float* pair[3];
    };
    struct Slot {
        Local local[2]{};
        std::unique_ptr<PrefixCache> cache;
        int base=0,extent=0;
        std::vector<int> tokens;
    };
    Slot slot[4];
    Plane original[2][4]{};
    Runner& run;
    ServiceBlock& verifier;
    KnownRows* known;
    bool markers;
    int current=0;
public:
    struct Job {
        std::vector<int> ids;
        VisualRows images;
        long moves=0;
        double wait=0;
        int limit=0,emitted=0,best=-1,last=-1,reused=0;
        float temp=0,top_p=1;
        std::mt19937_64 rng;
        ServiceBlock::Request proposals;
        std::chrono::steady_clock::time_point begin{},first{};
        bool active=false,decoding=false,reusable=false;
        int length()const{return int(ids.size());}
    } jobs[4];

    Sequences(Runner& r,ServiceBlock& v,KnownRows* k,std::unique_ptr<PrefixCache> first):
            run(r),verifier(v),known(k),markers(v.chat_cache!=nullptr){
        require(first && v.head,"concurrency requires prefix and draft state");
        slot[0].cache=std::move(first);
        for(int i=1;i<4;i++)slot[i].cache=std::make_unique<PrefixCache>(run,true);
        for(int rank=0;rank<2;rank++){
            auto& c=*run.c[rank];c.select();
            for(int j=0;j<4;j++){
                auto& l=c.layer[2+6*j];
                original[rank][j]={l.keys,l.compressed};
            }
            for(int i=0;i<4;i++){
                auto& s=slot[i].local[rank];
                for(int l=0;l<layers;l++)s.ring[l]=i?c.allocate<u16>(128*512):c.layer[l].ring;
                s.taps=i?c.allocate<u16>(128*3*hidden):c.taps;
                for(int j=0;j<3;j++){
                    s.pair[j]=i?c.allocate<float>(1024):c.layer[2+6*j].pair;
                    s.draft[j]=i?c.allocate<u16>((spark::window+spark::width)*512):v.head->gpu[rank].l[j].cache;
                }
            }
            size_t avail,total;
            HIP_OK(hipMemGetInfo(&avail,&total));
            require(avail>(256ull<<20),"concurrent history VRAM margin");
            printf("concurrency rank=%d free=%.1f MiB\n",rank,avail/1048576.);
        }
    }
    // A retained mark is valid only while the corresponding physical rows
    // still belong to the same slot. Invalidate idle overlaps before writing.
    void admit(int id,int base,int extent,int n,int limit,bool reuse){
        require(!jobs[id].active && base>=0 && base%128==0 &&
                extent>=n+limit && extent%128==0 && extent<=flash256::capacity &&
                base<=history_capacity()-extent,"bad context reservation");
        auto& s=slot[id];
        for(int j=0;j<4;j++)if(j!=id){
            auto& b=slot[j];
            if(base<b.base+b.extent && b.base<base+extent){
                require(!jobs[j].active,"overlapping active contexts");
                b.cache->clear();b.extent=0;
            }
        }
        if(!reuse || base!=s.base)s.cache->clear();
        s.cache->restrict_to(extent);
        s.base=base;s.extent=extent;
        jobs[id]=Job{};
        jobs[id].active=true;
        jobs[id].reusable=reuse;
    }
    void release_prefix(Job& job,bool cancelled){
        // Only a retained prefix can keep an idle range. In particular a
        // completed no-cache request must not permanently disable scratch
        // loans above 32K for unrelated clients on lower slots.
        require(&job==jobs+current && job.active,"unbound stream release");
        auto& s=slot[current];
        auto& cache=*s.cache;
        if(cache.protects_history() || (job.reusable && !cancelled)){
            cache.finish(job.length());
            s.extent=std::min(s.extent,cache.device_extent());
        }else{
            cache.clear();
            s.extent=0;
        }
    }
    // Draft for two clients together and divide the verifier rows between
    // them. An empty result means that they have to draft one by one.
    struct Joint {const int* ids=nullptr;std::array<int,2> take{};};
    Joint draft_pair(std::span<const int> slots){
        constexpr int rows=spark_gpu::pair_rows;
        auto* head=verifier.head;
        if(!head || !head->pairs() || slots.size()!=2)return {};
        require(slots[0]!=slots[1],"duplicate pair");
        int caps[2],from[2];bool sampled[2];
        spark::Engine::Context in[2];
        for(int i=0;i<2;i++){
            auto& j=jobs[slots[i]];
            require(j.active && j.decoding && j.last!=1 && !j.proposals.queued(),"invalid pair");
            bind(slots[i],false);
            const int pos=int(run.tokens.size());
            caps[i]=std::min(rows,DraftPolicy::budget(pos,j.limit-j.emitted,verifier.short_tail));
            if(!caps[i])return {};
            sampled[i]=j.temp>0;
            from[i]=std::max(j.proposals.seeded,pos-spark::window);
            require(pos>from[i],"pair seed");
            in[i].anchor=j.last;in[i].pos=pos;
            for(int r=0;r<2;r++)for(int k=0;k<spark::stages;k++)in[i].cache[r][k]=head->gpu[r].l[k].cache;
        }
        StepWatch::Token guard(run.watch,0);
        auto begin=std::chrono::steady_clock::now();
        for(int i=0;i<2;i++){
            bind(slots[i],false);
            head->seed(from[i],in[i].pos-from[i]);
            jobs[slots[i]].proposals.seeded=in[i].pos;
        }
        Joint out{head->propose_pair(in)};
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        for(int id:slots)jobs[id].proposals.drafting+=elapsed/2;
        out.take=DraftPolicy::share(head->margins,rows,caps,sampled,verifier.threshold);
        return out;
    }
    // Build a ragged batch. Give every stream an anchor before assigning
    // the remaining verifier budget. Each draft sees only its own history.
    template<class Sample> void step(Dynamic& source,std::span<const int> slots,int budget,Sample sample,bool dual=false){
        bool full_scores=false;
        int ids[6]{},used=0;
        ServiceBlock::Segment pack[4];
        ServiceBlock::Request* requests[4];
        unsigned seen=0;
        require(slots.size()>=2 && slots.size()<=4 && budget>=int(slots.size()) && budget<=6,"batch size");
        const Joint joint=dual?draft_pair(slots):Joint{};
        for(size_t i=0;i<slots.size();i++){
            int id=slots[i];
            require(id>=0 && id<4 && !(seen&(1u<<id)),"invalid stream batch");
            seen|=1u<<id;
            auto& j=jobs[id];
            auto& q=j.proposals;
            require(j.active && j.decoding && j.emitted>0 && j.emitted<j.limit &&
                    j.last!=1 && !q.queued(),"invalid decode turn");
            bind(id,false);
            requests[i]=&q;
            int left=slots.size()-i;
            int extra=(budget-used-1)/left;
            int n=1;
            ids[used]=j.last;
            if(j.temp)full_scores=true;
            if(joint.ids){
                std::copy_n(joint.ids+spark_gpu::pair_rows*i,joint.take[i],ids+used+1);
                n+=joint.take[i];
                q.target_draw=q.target_draw || j.temp;
            }else if(dual){
                // Give each independent context at most two extra rows.
                // The walk stops after a weak gap. Never read a skipped margin.
                int cap=std::min(2,DraftPolicy::budget(run.tokens.size(),j.limit-j.emitted,verifier.short_tail));
                require(slots.size()==2 && budget==6 && used+cap<6,"dual draft budget");
                if(cap){
                    verifier.draft(q,run,source,j.last,ids+used,cap);
                    const auto* g=verifier.head->margins;
                    if(g[0]>=(j.temp?2.2f:1.5f)){
                        ++n;
                        if(cap==2 && g[0]>=verifier.threshold && g[1]>=(j.temp?3.8f:2.5f))++n;
                    }
                }
                if(j.temp)q.target_draw=true;
            }else if(!j.temp && extra){
                int cap=std::min(extra,DraftPolicy::budget(run.tokens.size(),j.limit-j.emitted,verifier.short_tail));
                if(cap)n+=verifier.draft(q,run,source,j.last,ids+used,cap);
            }
            run.tokens.insert(run.tokens.end(),ids+used,ids+used+n);
            pack[i]=verifier.capture(used,n);
            used+=n;
        }
        verifier.verify_pack(run,source,std::span(pack,slots.size()),std::span(ids,used),
                             std::span(requests,slots.size()),full_scores,dual,[&](int i,int row,int best){
                                 auto& j=jobs[slots[i]];
                                 return j.temp?sample(verifier.row_logits(0,row),verifier.row_logits(1,row),
                                                      best,j.temp,j.top_p,j.rng):best;
                             });
        for(size_t i=0;i<slots.size();i++){
            auto& j=jobs[slots[i]];
            // Ordinary packed sampling has no speculative rows.
            if(j.temp && !dual){
                auto& q=j.proposals;
                int row=pack[i].offset;
                require(q.tail==1 && !q.head && pack[i].n==1,"sampled draft");
                q.ready[0]=sample(verifier.row_logits(0,row),verifier.row_logits(1,row),
                                  q.ready[0],j.temp,j.top_p,j.rng);
            }
            bind(slots[i],false);
            run.tokens.resize(pack[i].pos+pack[i].keep);
        }
    }
    // Idle prefixes and active contexts keep their rows, with room for
    // one verifier group after each range.
    void hold(AssistStore& store)const{
        for(auto& s:slot)if(s.extent)store.hold(s.base,s.base+s.extent+8);
    }
    bool lendable()const{
        for(auto& s:slot)if(s.extent && s.base+s.extent>32768)return false;
        return true;
    }
    PrefixCache* bind(int id,bool opening){
        require(jobs[id].active,"inactive context");
        auto& s=slot[id];
        if(id!=current || opening){
            if(id!=current){
                run.tokens.swap(slot[current].tokens);
                run.tokens.swap(s.tokens);
                current=id;
            }
            for(int rank=0;rank<2;rank++){
                auto& c=*run.c[rank];auto& m=s.local[rank];
                for(int l=0;l<layers;l++){
                    auto& a=c.layer[l];
                    a.ring=m.ring[l];
                    if(l<2)continue;
                    int j=std::min(3,(l-2)/6);
                    size_t offset=s.base/(j==3?1:2);
                    a.compressed=original[rank][j].rows+offset*512;
                    a.keys=original[rank][j].key+offset*128;
                }
                c.taps=m.taps;
                for(int j=0;j<3;j++){
                    c.layer[2+6*j].pair=m.pair[j];
                    verifier.head->gpu[rank].l[j].cache=m.draft[j];
                }
                verifier.bind_history(rank);
                if(known)known->bind_history(rank);
            }
            if(markers)verifier.chat_cache=s.cache.get();
        }
        return s.cache.get();
    }
};
}
