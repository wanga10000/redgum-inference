// Two causal subgroups share the transaction. While the CPU works on
// subgroup A the GPUs run attention for B in the same layer. While the
// CPU works on B the GPUs can start A in the following layer. The last
// gather of each subgroup is ordered before that subgroup's next join.
template<class Source> void stagger(int n,Source& source,std::span<const Segment> pack={}){
    require(n>=2 && n<=6 && (run.c[0]->mode&256) && (run.c[1]->mode&256),
            "staggered verifier configuration");
    struct Slice{int first,size;};
    Slice part[2]={{0,n/2},{n/2,n-n/2}};
    // Two clients may have different numbers of causal draft rows.
    // Keep each history and its rollback slot together.
    const bool paired=dual && pack.size()==2,late=wanga::speed(4);
    const bool defer=paired || late;
    if(paired){part[0]={0,pack[1].offset};part[1]={pack[1].offset,n-pack[1].offset};}
    Assist previous(buffers);
    Plan plans[Max];
    auto drain=[&](int r,Slice prev){
        auto& host=*run.cpu[r];auto& a=side[r];
        host.drain();
        if(direct_rows)return;
        int j=0;
        for(int t=prev.first;t<prev.first+prev.size;t++)
            for(int i=0;i<plans[t].count;i++)
                std::copy_n(host.y(j++),hidden,a.result+(t*chosen+i)*hidden);
    };
    auto gather=[&](int r,Slice prev){
        auto& d=*run.c[r];auto& a=side[r];verify::Masks m{};
        for(int j=0;j<prev.size;j++)m.row[j]=plans[prev.first+j].mask;
        verify::gather(a.state+prev.first,prev.size,m,a.mapped+prev.first*chosen*hidden,d.stream);
        d.announce(1);
    };
    for(int pass=0;pass<layers*2;pass++){
        int l=pass/2;
        auto [base,width]=part[pass%2];
        auto prev=part[1-pass%2];
        run.watch.layer.store(l,std::memory_order_relaxed);
        if(!base && run.reader && (l==1 || l==14)){
            int i=l==14;
            auto data=run.reader->take(i);
            for(int t=0;t<n;t++)for(auto& a:side)
                std::copy_n(data[t].data(),6144,a.grams+(2*t+i)*6144);
            if(trace_cost)cost.tick(cost.input);
        }
        bool split=version==13 && project_grams(l,base,width);
        run.both([&](int r){
            Card& d=*run.c[r];d.select();auto& a=side[r];
            auto* state=a.state+base;
            if(l){
                d.await_peer(*run.c[1-r],1);
                verify::join(state,side[1-r].state+base,width,d.stream);
            }
            run.watch.ranks[r].set("stagger_attention");
            if(!split && d.layer[l].gate)for(int t=base;t<base+width;t++)
                d.put(a.state[t].ngram,a.grams+(2*t+(l==14))*6144,6144);
            if(d.taps && l>=37)ds::capture_mean(d.trial_taps,state,l-37,base,width,d.stream);
            if(split)fetch_grams(r,base,width);
            verify::first(state,width,d.layer[l],d.stream,split);
            if(pack.empty())verify::cache_sequence(state,a.index+base,a.undo,start+base,width,d.layer[l],d.stream,base);
            else if(paired)packed_attention(r,l,pack.subspan(pass%2,1),pass%2);
            else packed_attention(r,l,pack.subspan(base,width),base);
            verify::parallel_outputs(state,width,d.layer[l],d.stream);
            d.announce(0);
        },false);
        run.both([&](int r){
            Card& d=*run.c[r];d.select();auto& a=side[r];
            d.await_peer(*run.c[1-r],0);
            verify::route(a.state+base,side[1-r].state+base,width,d.layer[l],a.published+base,d.route_opt,d.stream);
            HIP_OK(hipEventRecord(d.completed,d.stream));
            verify::shared(a.state+base,width,d.layer[l],device_lut(d.hot.get()),d.stream);
            if(pass){
                run.watch.ranks[r].set("stagger_drain");
                // The other attention pass hides the upload. Enqueue
                // consumption and the used event before reusing the lane.
                if(defer)previous.compute(r,d,a.state+prev.first);
                if(!late)drain(r,prev);
            }else{
                // The first group can pre-wake its CPU team once the
                // local output projection finishes. The route completion
                // event below still guards publication of the actual rows.
                if(stagger_arm_after_attention)HIP_OK(hipEventSynchronize(d.announced[0]));
                run.cpu[r]->arm();
            }
            run.watch.ranks[r].set("route_sync");
            HIP_OK(hipEventSynchronize(d.completed));
        },false);
        if(trace_cost)cost.tick(cost.route);
        require(!memcmp(side[0].post+base,side[1].post+base,width*sizeof(ds::Post)),
                "staggered route disagreement");
        for(int t=base;t<base+width;t++){
            auto& route=side[0].post[t].route;
            run.check(route);
            plans[t]=source.at(start+t,run,l,route);
            require(plans[t].local+plans[t].count==chosen,"staggered missing assignment");
        }
        Assist extra(buffers);
        if(balance){
            extra.redirect(assist_store,l,plans+base,side[0].post+base,width);
            if(pack.empty())extra.select(plans+base,width,6,2,1,heat);
            else extra.select(plans+base,width,assist_min,assist_max,1,heat,second_min);
        }
        if(trace_cost){
            const u8* seen[Max*chosen];int different=0;
            for(int t=base;t<base+width;t++)for(int i=0;i<plans[t].count;i++){
                cost.cold++;
                auto ptr=plans[t].ptr[0][i];
                if(std::find(seen,seen+different,ptr)==seen+different)seen[different++]=ptr;
            }
            cost.distinct+=different;cost.nonempty+=different>0;
        }
        run.both([&](int r){
            Card& d=*run.c[r];d.select();
            auto& host=*run.cpu[r];auto& a=side[r];
            const u8* w[Max*chosen];const u16* x[Max*chosen];u16* out[Max*chosen];int rows=0;
            for(int t=base;t<base+width;t++)for(int i=0;i<plans[t].count;i++){
                if(direct_rows)out[rows]=a.result+(t*chosen+i)*hidden;
                w[rows]=plans[t].ptr[r][i];x[rows++]=side[0].post[t].x;
            }
            // Late mode queues the GPU work first. The CPU team keeps its
            // previous rows until just before the next ones are published.
            auto submit=[&]{
                if(late && pass)drain(r,prev);
                if(rows)host.submit_rows(rows,w,x,direct_rows?out:nullptr);
                else host.disarm();
            };
            if(!late)submit();
            extra.begin(r);
            verify::Group g{};g.state=a.state;
            for(int t=base;t<base+width;t++)for(int i=0;i<plans[t].local;i++){
                g.loc[g.count]=t*chosen+i;
                g.weights[g.count++]=extra.resolve(r,d,plans[t].ids[i]);
            }
            verify::repeated(g,device_lut(d.hot.get()),3,d.stream);
            if(late)submit();
            if(!defer || pass==2*layers-1)extra.compute(r,d,a.state+base);
            if(pass)gather(r,prev);
            if(pass==2*layers-1){
                drain(r,part[1]);
                gather(r,part[1]);
            }
        },false);
        if(defer)previous=extra;
        if(trace_cost)cost.tick(cost.experts);
    }
}
