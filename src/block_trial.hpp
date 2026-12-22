#pragma once
#include "wanga.hpp"
#include "runner.hpp"
#include "verify_device.hpp"
#include <span>
#include "assist.hpp"

namespace flash {
// Grouped greedy verification. Run all positions through a layer
// before advancing. KV writes stay in order within the layer. Each token
// owns a different score scratchpad and selected index list. The compressed
// arrays and key rings are shared in causal order. After the decision,
// restore overwritten live rows and publish the last accepted half pair.
template<int Max> class BlockTrial {
    Runner& run;
    struct Side {
        ds::State* state;
        ds::Index* index;
        verify::Undo* undo;
        verify::Ends ends;
        ds::Post *post,*published;
        u16 *result,*mapped,*input,*grams,*gram_device;
        float* scores;
        verify::Peak *peaks,*published_peaks;
    } side[2]{};
    template<class T> static T* map(T* p){
        void* q=nullptr;HIP_OK(hipHostGetDevicePointer(&q,p,0));
        return static_cast<T*>(q);
    }
public:
    void bind_history(int r){
        auto& ends=side[r].ends;
        auto& layer=run.c[r]->layer;
        for(int l=0;l<layers;l++)ends.rings[l]=layer[l].ring;
        for(int i=0;i<3;i++)ends.pairs[i]=layer[2+6*i].pair;
    }
    // Each segment starts at an independently positioned causal boundary.
    // Its history span is stable across vector swaps until commit.
    struct Segment {
        int offset=0,pos=0,n=0,keep=0;
        std::span<const int> history;
        struct State {
            verify::Ends ends;
            u16 *taps,*keys[4],*rows[4];
            ds::Layer view(ds::Layer layer,int l)const{
                layer.ring=ends.rings[l];
                if(l>=2){
                    int j=std::min(3,(l-2)/6);
                    layer.compressed=rows[j];layer.keys=keys[j];
                    if(j<3 && l==2+6*j)layer.pair=ends.pairs[j];
                }
                return layer;
            }
        } state[2]{};
    };
    Segment capture(int offset,int n){
        Segment part{};
        part.offset=offset;part.n=n;part.pos=int(run.tokens.size())-n;
        part.history=run.tokens;
        for(int r=0;r<2;r++){
            auto& s=part.state[r];
            auto& d=*run.c[r];
            s.ends=side[r].ends;s.taps=d.taps;
            for(int i=0;i<4;i++){
                auto& l=d.layer[2+6*i];
                s.keys[i]=l.keys;s.rows[i]=l.compressed;
            }
        }
        return part;
    }
    unsigned accept(std::span<Segment> pack){
        unsigned committed=0;
        int offset=0;
        for(auto& part:pack){
            require(part.offset==offset && offset+part.n<=pending,"bad packed commit");
            int k=1;
            while(k<part.n && top[offset+k-1]!=1 && top[offset+k-1]==part.history[part.pos+k])k++;
            part.keep=k;
            committed|=((1u<<k)-1)<<offset;
            offset+=part.n;
        }
        require(pending && offset==pending,"missing packed rows");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            for(size_t i=0;i<pack.size();i++){
                auto& p=pack[i];
                auto& s=p.state[r];
                verify::commit(side[r].undo+i,s.ends,p.pos,p.n,p.keep,c.stream);
                ds::publish_mean(s.taps,c.trial_taps+p.offset*3*hidden,p.pos,p.keep,c.stream);
            }
        });
        pending=0;
        return committed;
    }
    int version=1;
    bool direct_rows=false;
    bool dual=false,pipeline=false;
    int assist_min=4,assist_max=2,second_min=6;
    void packed_attention(int r,int l,std::span<const Segment> pack,int slot){
        auto& d=*run.c[r];auto& a=side[r];
        verify::Segment rows[4];
        int base=pack.front().offset;
        for(size_t i=0;i<pack.size();i++){
            auto& p=pack[i];
            auto v=p.state[r].view(d.layer[l],l);
            rows[i]={p.pos,p.n,p.offset-base,v.ring,v.compressed,v.keys,v.pair};
        }
        verify::cache_packed(a.state+base,a.index+base,a.undo+slot,rows,pack.size(),d.layer[l],d.stream);
    }
    bool fused=std::getenv("REDGUM_SEPARATE_ATTENTION")==nullptr;
    int wide_wait=-1;
    bool balance=false;
    bool stagger_arm_after_attention=std::getenv("DS_STAGGER_ARM_AFTER_ATTN")!=nullptr;
    bool partial=std::getenv("DS_PARTIAL_DOWN")!=nullptr;
    long split_groups[2]{};
    long gram_early[2]{},gram_blocks=0;
    AssistStore* assist_store=nullptr;
    const Heat* heat=nullptr;
    std::unique_ptr<Assist::Lane> buffers[2];
    void stage_weights(){
        for(int r=0;r<2;r++)buffers[r]=std::make_unique<Assist::Lane>(*run.c[r]);
    }
    // Only the coordinator updates these estimates, between rank tasks.
    // A prediction changes when CPU workers wake, never which rows run.
    double forecast[Max+1][layers]{};
    // 0 hints at submission, 1 relies on job publication alone, and
    // 2 wakes at attention completion while routing executes.
    int hint_mode=0;
    bool trace_cost=false;
    // Wall time from the host. Consecutive route intervals include GPU
    // work left in the queue by the previous layer. No new device syncs.
    struct Cost{
        int cold=0,distinct=0,nonempty=0;
        double input=0,route=0,experts=0,head=0;
        std::chrono::steady_clock::time_point last{};
        void tick(double& stage){
            auto next=std::chrono::steady_clock::now();
            stage+=std::chrono::duration<double,std::milli>(next-last).count();
            last=next;
        }
    } cost;
    // The previous route has completed on both ranks at this boundary.
    // Record both events before either stream waits. The route in this
    // layer cannot reuse completed until both waits have been enqueued.
    bool gram_shape(int l,int n)const{
        if((l!=1 && l!=14) || n<2 || n>4)return false;
        for(int r=0;r<2;r++){
            const auto& layer=run.c[r]->layer[l];
            const auto& w=layer.ngram;
            if(!layer.gate || (w.bits!=ds::mx8 && (!w.striped || w.bits!=6)) || w.width!=6144 || w.rows!=25600)return false;
        }
        return true;
    }
    bool project_grams(int l,int base,int n){
        if(!gram_shape(l,n))return false;
        run.both([&](int r){
            auto& d=*run.c[r];d.select();auto& a=side[r];
            for(int t=base;t<base+n;t++)
                d.put(a.state[t].ngram,a.grams+(2*t+(l==14))*6144,6144);
            verify::gram_half(a.state+base,n,d.layer[l].ngram,r,d.stream);
            HIP_OK(hipEventRecord(d.completed,d.stream));
        },false);
        return true;
    }
    void fetch_grams(int r,int base,int n){
        auto& d=*run.c[r];
        HIP_OK(hipStreamWaitEvent(d.stream,run.c[1-r]->completed,0));
        verify::gram_fetch(side[r].state+base,side[1-r].state+base,n,r,d.stream);
    }
    #include "stagger.inc"
    explicit BlockTrial(Runner& engine):run(engine){
        for(int r=0;r<2;r++){
            Card& d=*run.c[r];d.select();
            Side& a=side[r];
            a.state=d.allocate<ds::State>(Max);
            a.index=d.allocate<ds::Index>(Max);
            a.undo=d.allocate<verify::Undo>(4);
            bind_history(r);
            a.post=d.pinned<ds::Post>(Max);
            a.published=map(a.post);
            a.result=d.pinned<u16>(Max*chosen*hidden);
            a.mapped=map(a.result);
            a.input=d.pinned<u16>(Max*hidden);
            a.grams=d.pinned<u16>(Max*2*6144);
            a.gram_device=map(a.grams);
            a.scores=d.pinned<float>(Max*64640);
            a.peaks=d.pinned<verify::Peak>(Max*verify::peak_parts);
            a.published_peaks=map(a.peaks);
        }
    }
    const float* logits(int r,int t){return side[r].scores+64640*t;}
    static_assert(Max>=1 && Max<=verify::width);
    int start=0,pending=0,top[Max]{};
    int keep(int k){
        require(pending && k>=0 && k<=pending && int(run.tokens.size())==start+pending,"invalid block commit");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            verify::commit(side[r].undo,side[r].ends,start,pending,k,c.stream);
            if(c.taps && k)ds::publish_mean(c.taps,c.trial_taps,start,k,c.stream);
        });
        run.tokens.resize(start+k);
        pending=0;
        return k?top[k-1]:-1;
    }
    // The first input was emitted by the target. Keep subsequent
    // candidates only if the previous target row selected them.
    // The full proposal is still in the rings. Publish only its final
    // compressor pair. greedy() restores the committed boundary next.
    void preview_pair(){
        require(pending && int(run.tokens.size())==start+pending,"invalid preview");
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            verify::commit(side[r].undo,side[r].ends,start,pending,pending,c.stream);
        },false);
    }
    struct Decision {int accepted,next;};
    Decision greedy(){
        require(pending && int(run.tokens.size())==start+pending,"no pending block");
        int k=1;
        while(k<pending && top[k-1]!=1 && top[k-1]==run.tokens[start+k])k++;
        return {k-1,keep(k)};
    }
    template<class Source>int evaluate(std::span<const int> tokens,Source& source){
        require(!pending,"pending verification");
        run.tokens.clear();
        propose(tokens,source);
        return keep(pending);
    }
    template<class Source>void propose(std::span<const int> tokens,Source& source,bool greedy_only=false,
                                        std::span<const Segment> pack={}){
        // Sampling and known input appends can consume complete logits.
        // When the host treats denormals as zero, retain its original scan.
        bool compact=greedy_only && !(_mm_getcsr()&_MM_DENORMALS_ZERO_MASK);
        if(trace_cost){cost={};cost.last=std::chrono::steady_clock::now();}
        int n=tokens.size();
        start=pack.empty()?int(run.tokens.size()):0;
        require(n>0 && n<=Max && !pending && start+n<=flash256::capacity,"invalid trial block");
        for(int token:tokens)require(token>=0 && token<129280,"invalid candidate");
        StepWatch::Token guard(run.watch,start);
        run.watch.main.set("block");
        pending=n;
        const bool saved_direct=direct_rows;
        if(wanga::speed(4))direct_rows=true;
        const bool across=version>=4 && (n==3 || n==5 || n==6 ||
                                        (version>=11 && (n==2 || n==4)));
        const bool inputs=across && version>=5;
        if(pack.empty()){
            run.tokens.insert(run.tokens.end(),tokens.begin(),tokens.end());
            if(run.reader)run.reader->begin(run.tokens,n);
        }else{
            require(pack.size()<=4 && inputs && version==13 && run.reader &&
                    (run.c[0]->mode&256) && (run.c[1]->mode&256),"packed verifier configuration");
            std::span<const int> rows[Max];
            int offset=0;
            for(auto& p:pack){
                require(p.offset==offset && p.pos>=0 && p.n>0 && offset+p.n<=n &&
                        int(p.history.size())==p.pos+p.n && p.pos+p.n<=flash256::capacity,"packed rows");
                for(int j=0;j<p.n;j++)rows[offset++]=p.history.first(p.pos+j+1);
            }
            require(offset==n,"packed row count");
            run.reader->begin(std::span(rows,n));
        }
        for(int t=0;t<n;t++){
            int token=tokens[t];
            auto x=side[0].input+t*hidden;
            run.embed.copy(token,x);
            std::copy_n(x,hidden,side[1].input+t*hidden);
            if(!run.reader)for(int i=0;i<2;i++){
                Engram::Embedding data;
                run.eng.read(run.eng.address(i?14:1,std::span(run.tokens).first(start+t+1)),data);
                for(auto& a:side)std::copy_n(data.data(),6144,a.grams+(2*t+i)*6144);
            }
        }
        run.both([&](int r){
            Card& d=*run.c[r];d.select();auto& a=side[r];
            if(pack.empty())verify::save(a.undo,a.ends,start,n,d.stream);
            else for(size_t i=0;i<pack.size();i++){
                auto& p=pack[i];
                verify::save(a.undo+i,p.state[r].ends,p.pos,p.n,d.stream);
            }
            for(int t=0;t<n;t++){
                d.put(a.state[t].x,a.input+t*hidden,hidden);
                ds::begin(a.state+t,d.stream);
            }
        },false);
        if(trace_cost)cost.tick(cost.input);
        const int split_min=version==12?4:version==13?5:version==14?3:version==15?2:7;
        // Only the two verifier producers publish CPU work until the
        // group completes. Waiting workers read this hint atomically.
        int old_wait[2]{};
        if(n>=4 && wide_wait>=0)
            for(int r=0;r<2;r++)old_wait[r]=run.cpu[r]->exchange_wait(wide_wait);
        // The projection uses only token embeddings and fixed weights.
        // Its result stays in kvtable until the gated layer consumes it.
        int prepared=-1;
        const bool overlap=version==13 && greedy_only && run.reader && n>=2 && n<=4;
        gram_blocks+=overlap;
        if(n>=split_min && pack.empty())stagger(n,source);
        else if(pipeline && ((n==4 && pack.size()==4) || (dual && n>=4 && pack.size()==2)))stagger(n,source,pack);
        else for(int l=0;l<layers;l++){
            using Time=std::chrono::steady_clock;
            auto& predicted=forecast[n][l];
            auto begin_layer=balance?Time::now():Time::time_point{};
            run.watch.layer.store(l,std::memory_order_relaxed);
            bool ready=prepared==l;
            if(!ready && run.reader && (l==1 || l==14)){
                if(trace_cost)cost.tick(cost.route);
                int i=l==14;
                auto data=run.reader->take(i);
                for(int t=0;t<n;t++)for(auto& a:side)
                    std::copy_n(data[t].data(),6144,a.grams+(2*t+i)*6144);
                if(trace_cost)cost.tick(cost.input);
            }
            bool split=ready || (inputs && version==13 && project_grams(l,0,n));
            run.both([&](int r){
                Card& d=*run.c[r];d.select();Side& a=side[r];
                run.watch.ranks[r].set("expert_wait");
                if(l)d.await_peer(*run.c[1-r],1);
                run.watch.ranks[r].set("attention");
                if(l && version>=7)verify::join(a.state,side[1-r].state,n,d.stream);
                for(int t=0;t<n;t++){
                    auto s=a.state+t;
                    if(l && version<7)ds::finish_experts(s,side[1-r].state[t].ffn,d.stream);
                    if(!split && d.layer[l].gate)d.put(s->ngram,a.grams+(2*t+(l==14))*6144,6144);
                }
                if(d.taps && l>=37)ds::capture_mean(d.trial_taps,a.state,l-37,0,n,d.stream);
                // An earlier projection precedes its layer's gather on
                // the same stream. The peer gather wait above covers it
                // even if intervening layers rerecord the gather event.
                if(ready)verify::gram_fetch(a.state,side[1-r].state,n,r,d.stream);
                else if(split)fetch_grams(r,0,n);
                if(inputs)verify::first(a.state,n,d.layer[l],d.stream,split);
                if(!pack.empty() && fused){
                    packed_attention(r,l,pack,0);
                }else if(!pack.empty()){
                    for(size_t i=0;i<pack.size();i++){
                        auto& p=pack[i];
                        auto layer=p.state[r].view(d.layer[l],l);
                        verify::cache_sequence(a.state+p.offset,a.index+p.offset,a.undo+i,p.pos,p.n,layer,d.stream);
                    }
                }else if(version>=8 && inputs && (d.mode&256))
                    verify::cache_sequence(a.state,a.index,a.undo,start,n,d.layer[l],d.stream);
                else for(int t=0;t<n;t++){
                    auto s=a.state+t;
                    auto layer=d.layer[l];layer.idx=a.index+t;
                    // A block starting at an odd position first consumes
                    // the accepted half from the prior token, read only.
                    int local=(start&1)+t;
                    if(layer.compressor && l<20 && !(t==0 && (start&1)))
                        layer.pair=a.undo->pair[(l-2)/6][local/2];
                    if(inputs)ds::attention_cache(s,layer,start+t,d.stream,d.mode);
                    else if(version>=3)ds::attention_values(s,layer,start+t,d.stream,d.mode,d.route_opt);
                    else ds::pre_attention(s,layer,start+t,d.stream,d.mode,d.route_opt);
                }
                if(across)verify::parallel_outputs(a.state,n,d.layer[l],d.stream);
                else if(version>=3)verify::outputs(a.state,d.layer[l],n,d.stream);
                d.announce(0);
            },false);
            run.both([&](int r){
                Card& d=*run.c[r];Side& a=side[r];
                run.watch.ranks[r].set("attention_wait");
                d.await_peer(*run.c[1-r],0);
                run.watch.ranks[r].set("route");
                if(version>=7)verify::route(a.state,side[1-r].state,n,d.layer[l],a.published,d.route_opt,d.stream);
                else for(int t=0;t<n;t++)
                    ds::select_experts(a.state+t,d.layer[l],side[1-r].state[t].a,d.stream,a.published+t,d.route_opt);
                HIP_OK(hipEventRecord(d.completed,d.stream));
                if(inputs)verify::shared(a.state,n,d.layer[l],device_lut(d.hot.get()),d.stream);
                else for(int t=0;t<n;t++)
                    ds::shared_expert(a.state+t,d.layer[l],device_lut(d.hot.get()),d.stream,d.route_opt);
                // During greedy verification wake the workers when local
                // attention finishes. The existing route completion check
                // protects the host buffer on every path.
                if(balance && (greedy_only || dual)){
                    HIP_OK(hipEventSynchronize(d.announced[0]));
                }else if(balance && predicted>65){
                    auto when=begin_layer+std::chrono::microseconds(int(predicted)-65);
                    while(Time::now()<when)_mm_pause();
                }
                if(hint_mode==2)HIP_OK(hipEventSynchronize(d.announced[0]));
                if(hint_mode!=1)run.cpu[r]->arm();
                run.watch.ranks[r].set("route_sync");
                if(!r)HIP_OK(hipEventSynchronize(d.completed));
            },false);
            if(trace_cost)cost.tick(cost.route);
            if(balance){
                auto us=std::chrono::duration<double,std::micro>(Time::now()-begin_layer).count();
                if(us>=50 && us<1300)
                    predicted=predicted?predicted+.2*std::clamp(us-predicted,-50.,30.):us;
            }
            Plan plans[Max];
            for(int t=0;t<n;t++){
                auto& route=side[0].post[t].route;
                run.check(route);
                plans[t]=source.at(start+t,run,l,route);
                require(plans[t].local+plans[t].count==chosen,"missing assignment");
            }
            Assist extra(buffers);
            if(balance){
                extra.redirect(assist_store,l,plans,side[0].post,n);
                // Only lower the threshold on the ordinary draft check.
                // After the first move, require six remaining assignments
                // to send another half over the same upload stream.
                if(!pack.empty())extra.select(plans,n,assist_min,assist_max,1,heat,second_min);
                else extra.select(plans,n,greedy_only?4:5,2,1,heat,greedy_only?6:0);
            }
            int first=hidden;
            if(partial && (greedy_only || dual) && balance && version==13 && !extra.jobs && assist_store &&
               run.cpu[0]->supports_partial() && run.cpu[1]->supports_partial()){
                int jobs=0;
                for(int t=0;t<n;t++)jobs+=plans[t].count;
                if(jobs==2 || jobs==3){
                    // Repeated weights need only one PCIe transfer. Keep
                    // separate gates and output locations for each use.
                    const u8* w[3]{};
                    int j=0;
                    for(int t=0;t<n;t++)for(int i=0;i<plans[t].count;i++)
                        w[j++]=plans[t].ptr[0][i];
                    bool shared=w[0]==w[1] || (jobs==3 && (w[0]==w[2] || w[1]==w[2]));
                    first=shared?0:(jobs==2?PartialDown::two:PartialDown::three);
                    ++split_groups[jobs-2];
                }
            }
            if(trace_cost){
                const u8* ids[Max*chosen];
                int unique=0;
                for(int t=0;t<n;t++){
                    auto& p=plans[t];
                    cost.cold+=p.count;
                    for(int i=0;i<p.count;i++){
                        auto ptr=p.ptr[0][i];
                        if(std::find(ids,ids+unique,ptr)==ids+unique)ids[unique++]=ptr;
                    }
                }
                cost.nonempty+=unique>0;
                cost.distinct+=unique;
            }
            // Use a transfer or a long CPU job to hide the projection.
            // Layer 1 owns the scratch until it is consumed. Only consider
            // layer 14 from layer 2 onwards. Never wait for storage here.
            const Engram::Embedding* early=nullptr;
            if(overlap && prepared!=14 && (l==0 || (l>=2 && l<14))){
                int cpu=0;
                for(int t=0;t<n;t++)cpu+=plans[t].count;
                int target=l==0?1:14;
                if((extra.jobs || (first==hidden && cpu>=3)) && gram_shape(target,n)){
                    early=run.reader->try_take(target==14);
                    if(early){
                        prepared=target;
                        ++gram_early[target==14];
                    }
                }
            }
            run.both([&](int r){
                Card& d=*run.c[r];d.select();Side& a=side[r];
                auto& host=*run.cpu[r];
                int at=0;
                auto submit=[&]{
                    while(at<n && !plans[at].count)at++;
                    if(at<n)host.submit(plans[at].count,plans[at].ptr[r],side[0].post[at].x);
                };
                int rows=0,loc[Max*chosen];
                verify::Partial tail{};
                if(version>=6){
                    const u8* w[Max*chosen];
                    const u16* x[Max*chosen];u16* out[Max*chosen];
                    for(int t=0;t<n;t++)for(int i=0;i<plans[t].count;i++){
                        if(first<hidden)loc[rows]=t*chosen+i;
                        if(direct_rows)out[rows]=a.result+(t*chosen+i)*hidden;
                        w[rows]=plans[t].ptr[r][i];
                        x[rows++]=side[0].post[t].x;
                    }
                    if(rows){
                        host.submit_rows(rows,w,x,direct_rows?out:nullptr,first);
                        if(first<hidden)tail=extra.start_partial(r,first,rows,w,loc);
                    }
                    else host.disarm();
                    at=n;
                }else submit();
                extra.begin(r);
                if(version>=2){
                    verify::Group g{};
                    g.state=a.state;
                    for(int t=0;t<n;t++)for(int i=0;i<plans[t].local;i++){
                        g.loc[g.count]=t*chosen+i;
                        g.weights[g.count++]=extra.resolve(r,d,plans[t].ids[i]);
                    }
                    if(version>=9)verify::repeated(g,device_lut(d.hot.get()),version==9?2:3,d.stream);
                    else verify::issue(g,device_lut(d.hot.get()),d.stream);
                }else for(int t=0;t<n;t++){
                    auto& p=plans[t];
                    if(p.local)hot_experts(d.hot.get(),p.ids,p.local,a.state[t].work.x,a.state[t].gpu[0],d.stream);
                }
                if(early){
                    int row=prepared==14;
                    for(int t=0;t<n;t++)std::copy_n(early[t].data(),6144,a.grams+(2*t+row)*6144);
                    verify::gram_load(a.state,a.gram_device+row*6144,n,d.stream);
                    verify::gram_half(a.state,n,d.layer[prepared].ngram,r,d.stream);
                }
                extra.compute(r,d,a.state);
                run.watch.ranks[r].set("host_drain");
                if(rows){
                    // Let the OS use both producer cores during larger
                    // jobs. Always wait for completion before gathering.
                    if(balance && rows>=2)
                        std::this_thread::sleep_for(std::chrono::microseconds(70*(rows-1)));
                    if(first<hidden)extra.finish_partial(r,d,a.state,host,tail);
                    host.drain();
                    int row=0;
                    if(!direct_rows)for(int t=0;t<n;t++)for(int i=0;i<plans[t].count;i++)
                        std::copy_n(host.y(row++),first,a.result+(t*chosen+i)*hidden);
                }
                while(at<n){
                    host.drain();
                    for(int j=0;j<plans[at].count;j++)
                        std::copy_n(host.y(j),hidden,a.result+(at*chosen+j)*hidden);
                    at++;
                    submit();
                }
                if(version>=7){
                    verify::Masks m{};
                    for(int t=0;t<n;t++)m.row[t]=plans[t].mask;
                    if(first<hidden)verify::gather_partial(a.state,n,m,a.mapped,first,d.stream);
                    else verify::gather(a.state,n,m,a.mapped,d.stream);
                }else for(int t=0;t<n;t++)
                    ds::combine(a.state+t,plans[t].mask,d.stream,a.mapped+t*chosen*hidden);
                d.announce(1);
                run.watch.ranks[r].set("second_sync");
                if(r)HIP_OK(hipEventSynchronize(d.completed));
            },false);
            require(!memcmp(side[0].post,side[1].post,n*sizeof(ds::Post)),"block posts differ");
            if(trace_cost)cost.tick(cost.experts);
        }
        run.both([&](int r){
            Card& d=*run.c[r];Side& a=side[r];
            d.await_peer(*run.c[1-r],1);
            if(version>=7)verify::join(a.state,side[1-r].state,n,d.stream);
            else for(int t=0;t<n;t++){
                ds::finish_experts(a.state+t,side[1-r].state[t].ffn,d.stream);
                if(version<3)ds::head(a.state+t,d.outnorm,d.lmhead,d.stream);
            }
            if(across)verify::parallel_head(a.state,n,d.outnorm,d.lmhead,d.stream);
            else if(version>=3)verify::head(a.state,d.outnorm,d.lmhead,n,d.stream);
            if(compact)verify::local_peaks(a.state,n,a.published_peaks,d.stream);
            else for(int t=0;t<n;t++){
                d.get(a.scores+t*64640,a.state[t].logits,64640);
            }
        });
        direct_rows=saved_direct;
        if(n>=4 && wide_wait>=0)
            for(int r=0;r<2;r++)run.cpu[r]->exchange_wait(old_wait[r]);
        for(int t=0;t<n;t++){
            int i=t*verify::peak_parts;
            top[t]=compact ? verify::winner(side[0].peaks+i,side[1].peaks+i,verify::peak_parts)
                           : top_id(logits(0,t),logits(1,t));
        }
        if(trace_cost)cost.tick(cost.head);
    }
};
}
