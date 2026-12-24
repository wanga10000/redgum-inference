#pragma once
#include "batch.h"
#include "movement.hpp"
#include "chat_placement.hpp"
#include "upload.hpp"
#include "prompt_pipe.hpp"
#include "workspace.hpp"
#include "prompt_reads.hpp"
#include "prompt_checks.hpp"
#include "prefix_cache.hpp"
#include "vision.hpp"

namespace flash {
struct Chunk {
    Card& c;
    ds::Prompt p{};
    ds::Selection* choices;
    u16* partial;
    int* items;
    u8* stage;
    std::unique_ptr<Upload> upload;
    std::unique_ptr<PromptPipe> pipe;
    int capacity;
    std::unique_ptr<Workspace> arena;
    explicit Chunk(Card& card,int n,int slots=0):c(card),capacity(n){
        require(n>=128 && n<=(slots?16384:6144) && n%128==0,"batch size");
        c.select();
        auto before=c.bytes;
        if(slots){
            arena=std::make_unique<Workspace>(c,slots);
            arena->layout(p,std::min(n,6144));
        }else{
            p.f=c.allocate<ds::Frame>(n);
            p.x=c.allocate<u16>(n*6144);
            p.partial=c.allocate<u16>(n*hidden);
            p.peer=c.allocate<u16>(n*hidden);
            p.scratch=c.allocate<u16>(n*hidden*chosen);
            p.query=c.allocate<u16>(n*16384);
            p.low=c.allocate<u16>(n*1280);
            p.window=c.allocate<u16>((n+128)*512);
            p.temp=c.allocate<u16>(n*4096);
            p.score=c.allocate<float>(n*experts);
            p.route=c.allocate<ds::Selection>(n);
            p.selected=c.allocate<int>(n*512);
            p.keep=c.allocate<int>(n*flash256::mask_words);
            p.items=c.allocate<int>(n*chosen);
        }
        p.weights=c.allocate<u16>(32*1024*1024);
        p.idx=c.allocate<ds::Index>(64);
        stage=c.allocate<u8>(Resident::stride);
        choices=c.pinned<ds::Selection>(n);
        items=c.pinned<int>(n*chosen);
        partial=c.pinned<u16>(n*hidden);
        size_t avail=0,total=0;
        HIP_OK(hipMemGetInfo(&avail,&total));
        printf("rank=%d batch=%d scratch=%.2f GiB remaining=%.2f GiB\n",c.card,n,(c.bytes-before)/double(GiB),avail/double(GiB));
        require(avail>512*1024*1024,"batch VRAM margin");
    }
    void begin(int start,int n,const Vector* embed,bool replay=false){
        c.select();
        require(start>=0 && !(start%2) && n>0 && n<=capacity && start+n<=flash256::capacity,"chunk bounds");
        p.n=n;p.start=start;p.from=replay?start:0;
        c.put(p.x,embed->data(),size_t(n)*hidden);
        ds::prompt_begin(p,c.stream);
    }
    void attention(int l,const Engram::Embedding* data,PrefixCache* cache=nullptr){
        c.select();
        if(data)c.put(p.x,data->data(),size_t(p.n)*6144);
        if(c.taps && l>=37)ds::capture_prompt_mean(c.taps,p,l-37,c.stream);
        ds::prompt_attention(p,c.layer[l],c.stream);
        if(cache)cache->capture(c,p,l);
        c.get(partial,p.partial,p.n*hidden);
    }
    void route(int l,const u16* peer,const VisualRows* visual=nullptr){
        c.select();c.put(p.peer,peer,p.n*hidden);
        if(visual){
            require(c.layer[l].router_bf && (p.mode&4),"visual routing requires BF16 prompt mode");
            // The projection staging area is idle until the next layer.
            auto bias=reinterpret_cast<float*>(p.weights);
            auto mask=reinterpret_cast<u8*>(bias+experts);
            c.put(bias,visual->bias+l*experts,experts);
            c.put(mask,visual->flags.data()+p.start,p.n);
            ds::vision_route(p,c.layer[l],c.stream,bias,mask);
        }else ds::prompt_route(p,c.layer[l],c.stream);
        c.get(choices,p.route,p.n);
    }
    void finish(const u16* peer){
        c.select();c.put(p.peer,peer,p.n*hidden);
        ds::prompt_finish(p,c.stream);
    }
};
struct Groups{
    std::array<int,experts+1> starts{};
    int active=0;
    Groups(Chunk& a,Chunk& b){
        int n=a.p.n;
        require(!memcmp(a.choices,b.choices,n*sizeof(ds::Selection)),"batch rank disagreement");
        for(int i=0;i<n;i++){
            Runner::check(a.choices[i]);
            for(auto e:a.choices[i].id)starts[1+e]++;
        }
        for(int e=0;e<experts;e++){
            active+=starts[e+1]!=0;
            starts[e+1]+=starts[e];
        }
        require(starts.back()==n*chosen,"unassigned experts");
        auto slot=starts;
        for(int i=0;i<n;i++)for(int j=0;j<chosen;j++){
            auto e=a.choices[i].id[j];
            a.items[slot[e]++]=i*chosen+j;
        }
        std::copy_n(a.items,n*chosen,b.items);
    }
};
struct PromptRunner {
    Runner& run;
    std::unique_ptr<Chunk> part[2];
    int capacity;
    std::vector<Vector> embeddings;
    std::vector<Engram::Embedding> rows;
    std::unique_ptr<PromptReads> prompt_reads;
    // Layer 1 of the next slice can reuse the prompt read buffer once
    // layer 14 has consumed this slice. No reader survives a yield.
    int ahead_start=-1;
    std::vector<int> ahead_prefix;
    void discard_ahead(){ahead_start=-1;ahead_prefix.clear();}
    bool prefetch=false;
    using Clock=std::chrono::steady_clock;
    PromptRunner(Runner& engine,int n,int slots=0):run(engine),capacity(n),embeddings(n),rows(n){
        for(int r=0;r<2;r++)part[r]=std::make_unique<Chunk>(*run.c[r],n,slots);
    }
    template<class Source>void experts_for(Chunk& d,int l,const Groups& g,Source& source){
        auto& c=d.c;auto& p=d.p;
        c.select();
        if constexpr(requires{source.data.pool[0].base;}){
            if(d.pipe){d.pipe->evaluate(d,l,g,source.data);return;}
        }
        c.put(p.items,d.items,p.n*chosen);
        auto table=device_lut(c.hot.get());
        ds::prompt_shared(p,c.layer[l],table,c.stream);
        for(int e=0;e<experts;e++){
            int count=g.starts[e+1]-g.starts[e];
            if(!count)continue;
            auto dev=source.weights(d,l,e);
            ds::prompt_expert(p,dev,g.starts[e],count,table,c.stream);
            if(d.upload)d.upload->used(c.stream,dev);
        }
        ds::prompt_sum(p,c.stream);c.get(d.partial,p.partial,p.n*hidden);
    }
    void restore_draft(){
        if(!part[0]->arena || !part[0]->arena->deferred)return;
        auto begin=Clock::now();
        run.both([&](int r){part[r]->arena->restore();},false);
        printf("deferred restore_s=%.4f\n",std::chrono::duration<double>(Clock::now()-begin).count());
    }
    template<class Source>int forward(std::span<const int> ids,Source& source,int start=0,
                      PrefixCache* cache=nullptr,const VisualRows* images=nullptr,bool more=false,
                      std::span<const int> continuation={}){
        require(ids.size() && ids.size()<=flash256::capacity,"prompt length");
        require(start>=0 && start<int(ids.size()) && start%2==0,"prompt offset");
        if(!start)run.tokens.clear();
        require(int(run.tokens.size())==start && std::equal(run.tokens.begin(),run.tokens.end(),ids.begin()),"prefix state");
        double times[6]={};
        auto begin=Clock::now(),last=begin;
        auto tick=[&](int k){
            auto now=Clock::now();times[k]+=std::chrono::duration<double>(now-last).count();last=now;
        };
        for(int id:ids)require(id>=0 && id<129280,"prompt token");
        // Engram addresses depend only on the input IDs. Both devices
        // must finish reading the previous buffer before it is reused.
        int need=std::min(start+capacity,int(ids.size()));
        bool ready=prefetch && !images && ahead_start==start &&
                   int(ahead_prefix.size())>=need &&
                   std::equal(ids.begin(),ids.begin()+need,ahead_prefix.begin());
        discard_ahead();
        bool extend=prefetch && prompt_reads && !images && more &&
                    continuation.size()>ids.size() && int(ids.size())-start==capacity;
        if(extend)require(continuation.data()==ids.data() &&
                          continuation.size()<=flash256::capacity,"read ahead range");
        auto read_rows=[&](int base,int layer){
            bool next=base==int(ids.size()) && extend;
            auto inputs=next?continuation:ids;
            int end=std::min(base+capacity,int(inputs.size()));
            for(int offset=base;offset<end;offset+=1024){
                source.check();
                int count=std::min(1024,end-offset);
                if(prompt_reads){
                    prompt_reads->fetch(layer,inputs,offset,count,rows.data()+offset-base);
                    continue;
                }
                reference::parallel(count,[&](int t){
                    if(images && images->flags[offset+t]){rows[offset+t-base].fill(0);return;}
                    auto address=run.eng.address(layer,ids.first(offset+t+1));
                    run.eng.read(address,rows[offset+t-base]);
                });
            }
        };
        std::future<void> lookahead;
        std::future<void> draft_reads[2];
        if(part[0]->arena){
            if constexpr(requires{source.data.transfers->commit();})source.data.transfers->commit();
            for(auto& d:part)d->arena->layout(d->p,std::min<int>(ids.size()-start,capacity));
            for(auto& d:part)if(d->pipe)d->pipe->reserve(*d->arena,int(ids.size())-start);
            size_t extra=part[0]->arena->extra;
            if(extra){
                source.check();
                auto need=part[0]->arena->host_needed()+part[1]->arena->host_needed();
                auto available=Guard::kb("MemAvailable:")*1024;
                if(available<=14*GiB+need){
                    for(auto& d:part)d->arena->conserve();
                    need=part[0]->arena->host_needed()+part[1]->arena->host_needed();
                    available=Guard::kb("MemAvailable:")*1024;
                }
                printf("workspace host available=%lu new_bytes=%zu reserve=%zu\n",available,need,size_t(12*GiB));
                require(available>12*GiB+need,"workspace host margin");
                run.both([&](int r){part[r]->arena->save();},false);
                source.check();
                printf("workspace reserved=%zu per_rank save_s=%.4f\n",extra,std::chrono::duration<double>(Clock::now()-begin).count());
            }
        }
        if(prefetch && !ready)lookahead=std::async(std::launch::async,read_rows,start,1);
        for(int base=start;base<int(ids.size());base+=capacity){
            int n=std::min(capacity,int(ids.size())-base);
            if(cache)cache->plan(base,n);
            run.tokens.insert(run.tokens.end(),ids.begin()+base,ids.begin()+base+n);
            const VisualRows* visual=images && base<images->end?images:nullptr;
            reference::parallel(n,[&](int t){
                if(visual && visual->flags[base+t]){
                    embeddings[t]=*visual->rows[base+t];
                    return;
                }
                run.embed.copy(ids[base+t],embeddings[t].data());
            });
            run.both([&](int r){part[r]->begin(base,n,embeddings.data(),cache && cache->replays(base));});tick(0);
            int assignments=0,active=0;
            PromptChecks probes;
            for(int l=0;l<layers;l++){
                if constexpr(requires{source.check(probes,l);})source.check(probes,l);
                else source.check();
                // At layer 15 both Engram reads needed by this chunk
                // have finished. Avoid all extra threads on a cache hit.
                if constexpr(requires{source.data.guard.check();}){
                    if(l==15 && base==start){
                        for(int r=0;r<2;r++){
                            auto* w=part[r]->arena.get();
                            if(w && w->draft_prefix()>w->retained)
                                draft_reads[r]=std::async(std::launch::async,
                                    [&,w]{w->prefetch_draft(source.data.guard);});
                        }
                    }
                }
                bool has=l==1||l==14;
                if(has){
                    if(prefetch){
                        if(!ready)lookahead.get();
                        ready=false;
                    }else read_rows(base,l);
                }
                tick(0);
                run.both([&](int r){
                    if constexpr(requires{source.data.loc;})
                        if(part[r]->pipe)part[r]->pipe->preload(l,source.data);
                    part[r]->attention(l,has?rows.data():nullptr,cache);
                });tick(1);
                if(prefetch && has){
                    int next=l==1?base:base+capacity;
                    if(next<int(ids.size()) || extend)lookahead=std::async(std::launch::async,read_rows,next,l==1?14:1);
                }
                run.both([&](int r){part[r]->route(l,part[1-r]->partial,visual);});
                Groups g(*part[0],*part[1]);
                active+=g.active;assignments+=g.starts.back();tick(2);
                source.before(l,g);tick(3);
                run.both([&](int r){experts_for(*part[r],l,g,source);});tick(4);
                run.both([&](int r){part[r]->finish(part[1-r]->partial);});tick(5);
                // Only a draft loan leaves all target slots intact. The
                // original source.after() drains the last layer's moves.
                if constexpr(requires{source.data.heat;})
                    if(!more && cache && !start && base+n==int(ids.size()) && cache->short_question(base+n)
                       && part[0]->arena && part[1]->arena && part[0]->arena->draft && part[1]->arena->draft)
                        warm_chat(source.data,l,n,part[0]->choices);
            }
            require(assignments==chosen*layers*n,"invalid batch coverage");
            printf("batch end=%d routed=%d shared=%d distinct=%d s input=%.3f attn=%.3f route=%.3f stage=%.3f moe=%.3f residual=%.3f\n",
                base+n,assignments,n*layers,active,times[0],times[1],times[2],times[3],times[4],times[5]);
        }
        run.both([&](int r){
            auto& c=*run.c[r];c.select();ds::prompt_last(part[r]->p,c.a,c.stream);c.output();
        });
        if(extend){
            lookahead.get();
            ahead_start=int(ids.size());
            int end=std::min(ahead_start+capacity,int(continuation.size()));
            ahead_prefix.assign(continuation.begin(),continuation.begin()+end);
        }
        for(auto& read:draft_reads)if(read.valid())read.get();
        if(more && part[0]->arena && part[0]->arena->draft && part[0]->arena->extra){
            for(auto& d:part)d->arena->defer();
        }else if(part[0]->arena && part[0]->arena->extra){
            auto t=Clock::now();
            run.both([&](int r){part[r]->arena->restore();},false);
            printf("workspace restore_s=%.4f\n",std::chrono::duration<double>(Clock::now()-t).count());
        }
        if constexpr(requires{source.after();})source.after();
        int best=top_id(run.c[0]->logits,run.c[1]->logits);
        float high=run.c[best/64640]->logits[best%64640];
        double dt=std::chrono::duration<double>(Clock::now()-begin).count();
        printf("batch n=%zu start=%d top=%d logit=%.7g elapsed_s=%.4f input_s=%.2f\n",
               ids.size(),start,best,high,dt,(ids.size()-start)/dt);
        return best;
    }
};
struct ResidentPrompt{
    Dynamic& data;
    void check(){data.guard.check();data.guard.throttle();}
    void check(PromptChecks& probes,int layer){probes.layer(data.guard,layer);}
    void before(int l,const Groups& groups){
        if(!data.active)return;
        u16 counts[experts];
        for(int e=0;e<experts;e++)counts[e]=groups.starts[e+1]-groups.starts[e];
        if(data.record.capacity()){
            if(!l)data.record.push_back(groups.starts.back()/chosen);
            data.record.insert(data.record.end(),counts,counts+experts);
        }
        data.heat.observe(l,groups.starts.back()/chosen,counts);
    }
    void after(){data.after();}
    const u8* weights(Chunk& d,int l,int e)const{
        int slot=data.loc[l*experts+e];
        const u8* host=nullptr;
        if(slot>=0){
            if(d.arena)host=d.arena->original(slot);
            if(!host)return resident_slot(d.c.hot.get(),slot);
        }else host=data.pool[d.c.card].base+Resident::stride*(~slot);
        if(d.upload)return d.upload->enqueue(host,d.c.stream);
        d.c.put(d.stage,host,Resident::stride);
        return d.stage;
    }
};
}

