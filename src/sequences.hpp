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
    void take(int id,int base,int extent){
        require(!jobs[id].active && base>=0 && base%128==0 &&
                extent%128==0 && extent<=flash256::capacity &&
                base<=history_capacity()-extent,"bad context reservation");
        for(int j=0;j<4;j++)if(j!=id){
            auto& b=slot[j];
            if(base<b.base+b.extent && b.base<base+extent){
                require(!jobs[j].active,"overlapping active contexts");
                b.cache->clear();b.extent=0;
            }
        }
    }
    void admit(int id,int base,int extent,int n,int limit,bool reuse){
        require(extent>=n+limit,"bad context reservation");
        take(id,base,extent);
        auto& s=slot[id];
        if(!reuse || base!=s.base)s.cache->clear();
        s.cache->restrict_to(extent);
        s.base=base;s.extent=extent;
        jobs[id]=Job{};
        jobs[id].active=true;
        jobs[id].reusable=reuse;
    }
    // WANGA_FUNC_15. Make an idle slot a copy of another idle chat, or move
    // the chat there. It has no checkpoints, so the next request replays.
    void copy(int from,int to,int base,int extent,bool move){
        require(from>=0 && from<4 && to>=0 && to<4 && from!=to && !jobs[from].active,"copied chat");
        take(to,base,extent);
        auto& a=slot[from];auto& b=slot[to];
        const int n=b.cache->adopt(*a.cache,extent);
        b.base=base;b.extent=(n+127)&~127;
        for(int rank=0;rank<2;rank++)for(int j=0;j<4;j++){
            const int ratio=j==3?1:2;
            auto& c=*run.c[rank];c.select();
            auto rows=[&](u16* data,int width){
                HIP_OK(hipMemcpyAsync(data+size_t(base/ratio)*width,data+size_t(a.base/ratio)*width,
                                      size_t(n/ratio)*width*sizeof(u16),hipMemcpyDeviceToDevice,c.stream));
            };
            rows(original[rank][j].rows,512);
            rows(original[rank][j].key,128);
        }
        if(move){a.cache->clear();a.extent=0;}
        printf("chat copy from=%d to=%d tokens=%d move=%d\n",from,to,n,move);
    }
    // Returns the rows that stay for the next request.
    int release_prefix(Job& job,bool cancelled){
        // Only a retained prefix can keep an idle range. In particular a
        // completed no-cache request must not permanently disable scratch
        // loans above 32K for unrelated clients on lower slots.
        require(&job==jobs+current && job.active,"unbound stream release");
        auto& s=slot[current];
        auto& cache=*s.cache;
        if(cache.protects_history() || (job.reusable && (!cancelled || wanga::func(16)))){
            cache.finish(job.length());
            s.extent=std::min(s.extent,cache.device_extent());
        }else{
            cache.clear();
            s.extent=0;
        }
        return s.extent;
    }
    // For two clients, share projections and expert weights during the
    // proposal only. Each request has its own prefix, DSpark keys and RNG.
    // Empty batches fall back to the independent path below.
    struct PairDraft {
        static constexpr int stride=spark::Engine::pair_width;
        bool active=false;
        int ids[2*stride]{};
        std::array<int,2> take{};
    };
    PairDraft combined(std::span<const int> slots){
        auto* d=verifier.head;
        if(!d || !d->can_batch() || verifier.early_moves)return {};
        require(slots.size()==2 && slots[0]!=slots[1],"draft pair");
        constexpr int n=PairDraft::stride;
        spark::Engine::PairInput info[2]{};
        float temp[2]{};
        int cap[2]{},start[2]{};
        // Do not change the active binding or seed either ring until
        // both requests have enough room for a draft.
        for(int t=0;t<2;t++){
            int k=slots[t];
            require(k>=0 && k<4,"draft slot");
            auto& j=jobs[k];
            auto& q=j.proposals;
            require(j.active && j.decoding && j.last!=1 && j.emitted>0 && j.emitted<j.limit && !q.queued(),
                    "draft turn");
            const int end=int(k==current?run.tokens.size():slot[k].tokens.size());
            cap[t]=std::min(n,DraftPolicy::budget(end,j.limit-j.emitted,verifier.short_tail));
            if(!cap[t])return {};
            start[t]=std::max(end-spark::window,q.seeded);
            require(end>=start[t] && start[t]>=0,"combined seed bounds");
            temp[t]=j.temp;
            info[t].token=j.last;
            for(int r=0;r<2;r++){
                auto& h=info[t].rank[r];
                h.at=end;
                for(int l=0;l<spark::stages;l++){
                    h.keys[l]=slot[k].local[r].draft[l];
                    require(h.keys[l] && (!t || info[0].rank[r].keys[l]!=h.keys[l]),"draft ring alias");
                }
            }
        }
        StepWatch::Token watch(run.watch,info[0].rank[0].at);
        auto begin=std::chrono::steady_clock::now();
        float gap[2*n]{};
        PairDraft batch;batch.active=true;
        for(int t=0;t<2;t++){
            auto& q=jobs[slots[t]].proposals;
            bind(slots[t],false);
            int end=info[t].rank[0].at;
            require(int(run.tokens.size())==end,"draft binding changed");
            if(end>start[t])d->seed(start[t],end-start[t]);
            q.seeded=end;
        }
        d->propose_two(info,batch.ids,gap);
        for(int i=0;i<2;i++)
            batch.take[i]=DraftPolicy::paired(gap+i*n,verifier.threshold,cap[i],temp[i]>0);
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        for(int i=0;i<2;i++){
            auto& q=jobs[slots[i]].proposals;
            q.drafting+=sec*.5;
            q.skipped+=batch.take[i]==0;
        }
        return batch;
    }
    // Build a ragged batch. Give every stream an anchor before assigning
    // the remaining verifier budget. Each draft sees only its own history.
    template<class Sample> void step(Dynamic& source,std::span<const int> slots,int budget,Sample sample,bool paired){
        bool full_scores=false;
        int ids[6]{},used=0;
        ServiceBlock::Segment pack[4];
        ServiceBlock::Request* requests[4];
        unsigned seen=0;
        require(slots.size()>=2 && slots.size()<=4 && budget>=int(slots.size()) && budget<=6,"batch size");
        const auto batch=paired?combined(slots):PairDraft{};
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
            if(batch.active){
                int add=batch.take[i];
                require(add>=0 && add<=batch.stride && used+add<6,"combined row limit");
                std::copy_n(batch.ids+i*batch.stride,add,ids+used+1);
                n+=add;
            }else if(paired || (!j.temp && extra)){
                int cap=std::min(paired?PairDraft::stride:extra,DraftPolicy::budget(run.tokens.size(),j.limit-j.emitted,verifier.short_tail));
                if(cap){
                    require(used+cap<6,"draft row budget");
                    using Mode=ServiceBlock::DraftMode;
                    auto mode=paired?(j.temp?Mode::paired_sampled:Mode::paired_greedy):Mode::ordinary;
                    n+=verifier.draft(q,run,source,j.last,ids+used,cap,nullptr,mode);
                }
            }
            run.tokens.insert(run.tokens.end(),ids+used,ids+used+n);
            pack[i]=verifier.capture(used,n);
            used+=n;
        }
        verifier.verify_pack(run,source,std::span(pack,slots.size()),std::span(ids,used),
                             std::span(requests,slots.size()),full_scores,paired,
                             [&](int i,int row,int best){
                                 auto& j=jobs[slots[i]];
                                 return sample(verifier.row_logits(0,row),verifier.row_logits(1,row),
                                               best,j.temp,j.top_p,j.rng);
                             });
        for(size_t i=0;i<slots.size();i++){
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
