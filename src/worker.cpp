// Local inference process. Only the HTTP frontend creates this subprocess.
// Write logs to stdout. Reserve a private pipe for one response token at a time.
#include "cpu_map.hpp"
#include "prompt.hpp"
#include "service_block.hpp"
#include "known_rows.hpp"
#include "sequences.hpp"
#include "../tests/context.hpp"
#include "../tests/index.hpp"
#include "../tests/causal.hpp"
#include "../tests/trial.hpp"
#include "../tests/links.hpp"
#include "../tests/transfers.hpp"
#include "../tests/wide.hpp"
#include "../tests/route_check.hpp"
#include "../tests/scheduler.hpp"
#include "../tests/adaptive.hpp"
#include "../tests/attention_speed.hpp"
#include "../tests/graph_probe.hpp"
#include "nucleus.hpp"
#include <random>
#include <cmath>
#include <fstream>
#include <iostream>
#include "wanga.hpp"
#include "parking.hpp"
using namespace flash;
using Clock=std::chrono::steady_clock;
int sample_logits(const float* left,const float* right,int best,float temp,float top_p,std::mt19937_64& rng){
    if(temp==0)return best;
    const double draw=std::generate_canonical<double,53>(rng);
    int token=top_p==1?sampled::locate(left,right,best,temp,draw)
                      :sampled::nucleus(left,right,best,temp,top_p,draw);
    if(token>=0)return token;
    constexpr int n=129280;
    auto value=[&](int i){return i<64640?left[i]:right[i-64640];};
    double high=value(best);
    static thread_local std::vector<double> p(n);
    double z=0;
    for(int i=0;i<n;i++)z+=(p[i]=std::exp((value(i)-high)/temp));
    if(top_p==1){
        double u=draw*z;
        for(int i=0;i<n;i++)if((u-=p[i])<0)return i;
        return n-1;
    }
    static thread_local std::vector<int> ids(n);
    std::iota(ids.begin(),ids.end(),0);
    int end=n;
    if(top_p<1){
        auto cmp=[&](int a,int b){return p[a]==p[b]?a<b:p[a]>p[b];};
        end=0;double sum=0;
        for(int k=256;k<2*n && sum<top_p*z;k*=2){
            int upto=std::min(k,n);
            std::partial_sort(ids.begin()+end,ids.begin()+upto,ids.end(),cmp);
            while(end<upto && sum<top_p*z)sum+=p[ids[end++]];
            if(upto==n)break;
        }
        z=sum;
    }
    double u=draw*z;
    for(int i=0;i<end;i++)if((u-=p[ids[i]])<0)return ids[i];
    return ids[end-1];
}
int main(int argc,char** argv)try{
    if(argc!=5)return 2;
    setvbuf(stdout,nullptr,_IOLBF,0);
    FILE* out=fdopen(std::stoi(argv[2]),"w");
    require(out,"pipe");
    int workers=std::stoi(argv[3]),gpu=std::stoi(argv[4]);
    wanga::report();
    require(workers>=4 && workers<=48 && workers%4==0,"worker count");
    Model model(argv[1]);
    Runner run(model);
    if(wanga::func(8)){
        // Remove one direction from everything the main model writes to the
        // residual streams. The file holds 5120 float32 values.
        const char* path=std::getenv("REDGUM_REFUSAL");
        require(path && *path,"WANGA_FUNC_8 needs REDGUM_REFUSAL");
        const char* text=std::getenv("REDGUM_REFUSAL_SCALE");
        const float scale=text && *text?std::stof(text):1.f;
        std::vector<float> direction(hidden);
        std::ifstream file(path,std::ios::binary);
        require(bool(file.read(reinterpret_cast<char*>(direction.data()),hidden*sizeof(float))) &&
                file.peek()==EOF,"refusal vector file");
        double norm=0;
        for(float v:direction)norm+=double(v)*v;
        require(std::isfinite(norm) && norm>0 && std::isfinite(scale),"refusal vector values");
        for(float& v:direction)v=float(v/std::sqrt(norm));
        for(int r=0;r<2;r++){run.c[r]->select();ds::set_refusal(direction.data(),scale);}
        run.c[0]->select();
        printf("refusal direction scale=%.3f\n",scale);
    }
    if(auto v=std::getenv("DS_ROW_READERS")){
        int n=std::stoi(v);
        run.reader=std::make_unique<EngramReads>(run.eng,n);
        printf("Engram readers=%d\n",n);
    }
    if(std::getenv("DS_GRAPH_PROBE")){graph_probe(run);return 0;}
    if(std::getenv("DS_SPEED")){attention_speed(run);return 0;}
    if(model.original.enabled()){
        // The legacy profile asks for Q5/Q6 striping. Verify the native
        // matrix types directly instead of allocating repacking scratch.
        for(const auto& c:run.c){
            require(c->lmhead.bits==ds::bf16_matrix || c->lmhead.bits==ds::bf16_head,"expected BF16 output head");
            for(const auto& layer:c->layer){
                for(const auto* w:{&layer.qa,&layer.qb,&layer.kv,&layer.ob,&layer.gu,&layer.down})
                    require(w->bits==ds::mx8 && !w->striped,"expected native MXFP8 projection");
                for(const auto& w:layer.oa)
                    require(w.bits==ds::mx8 && !w.striped,"expected native MXFP8 attention output");
                if(layer.gate)require(layer.ngram.bits==ds::mx8,"expected native Engram projection");
            }
        }
        printf("Native 1214 dense matrices verified on both GPUs, including the BF16 head\n");
    }else if(auto v=std::getenv("DS_STRIPE")){
        int mask=std::stoi(v);
        require(mask>0 && mask<=3,"stripe mask");
        for(auto& c:run.c)c->stripe_weights(mask,true);
    }
    std::unique_ptr<ServiceBlock> verifier;
    if(auto v=std::getenv("DS_LOOKUP")){
        int version=std::stoi(v);
        require(version>=3 && version<=13,"grouped verifier version");
        verifier=std::make_unique<ServiceBlock>(run,version);
        if(auto h=std::getenv("DS_WIDE_WAIT")){
            verifier->wide_wait(std::stoi(h));
            printf("grouped wait width>=4 spins=%s\n",h);
        }
        if(std::getenv("DS_DIRECT_ROWS")){
            verifier->mapped_results();
            printf("direct grouped CPU results enabled\n");
        }
        if(auto h=std::getenv("DS_GROUP_HINT")){
            verifier->grouped_hint(std::stoi(h));
            printf("grouped wakeup mode=%s\n",h);
        }
        if(std::getenv("DS_GROUP_LINKS")){
            verify::specialize_links(true);
            printf("grouped link and Engram projections enabled\n");
        }
        if(std::getenv("DS_KNOWN_PROJECTIONS")){
            verify::specialize(true);
            printf("selected grouped projections enabled\n");
        }
    }
    Policy policy;
    policy.limit=12;
    if(std::getenv("DS_RECENT")){
        policy.limit=16;
        policy.decay=.985f;
        policy.history=.04f;
    }
    if(std::getenv("DS_LESS_DMA")){
        policy.limit=16;
        policy.decay=.98f;
        policy.history=0;
        policy.min_gain=2.f;
    }
    if(std::getenv("DS_STRICT")){
        policy.relative=1.75f;
        policy.min_gain=2.25f;
    }
    const bool reset_heat=std::getenv("DS_RESET_HEAT");
    if(reset_heat)printf("placement resets except on cached short continuations\n");
    float prompt_hold=1.f;
    if(auto h=std::getenv("DS_PROMPT_HOLD")){
        require(reset_heat && std::getenv("DS_LESS_DMA") && std::getenv("DS_LAYER_MOVES"),
                "prompt hold requires per-request heat and per-layer placement");
        prompt_hold=std::stof(h);
        require(prompt_hold>=0.f && prompt_hold<=1.f,"prompt fraction");
        policy.decay=.99f;
        printf("placement prompt retention=%.2f\n",prompt_hold);
    }
    printf("placement decay=%.4f history=%.4f\n",policy.decay,policy.history);
    const bool layer_moves=std::getenv("DS_LAYER_MOVES");
    if(layer_moves){
        require(verifier && std::getenv("DS_SPARK") && std::getenv("DS_LESS_DMA") &&
                !std::getenv("DS_DRAFT_COMMIT"),"incompatible per-layer placement");
        policy.limit=std::stoi(std::getenv("DS_LAYER_MOVES"));
        require(policy.limit>=1 && policy.limit<=32,"placement batch size");
        printf("per-layer transfer limit=%d\n",policy.limit);
    }
    int layout=std::getenv("DS_LAYOUT")?std::stoi(std::getenv("DS_LAYOUT")):0;
    printf("cpu layout=%d workers=%d\n",layout,workers);
    if(std::getenv("DS_LONG_INDEX"))for(auto& rank:run.c)check_index(*rank);
    run.reserve(gpu+policy.limit,workers/2,layout);
    if(auto v=std::getenv("DS_PAIR_UNITS")){
#ifdef FLASH_PAIR_ROWS
        int units=std::stoi(v);
        require(verifier && layout==7 && units>=4 && units<=8,"paired verifier settings");
        for(auto& team:run.cpu)team->configure_pairs(units);
        printf("CPU paired expert weight=%d/4\n",units);
#else
        (void)v;
        throw std::runtime_error("paired rows require compact worker-spark");
#endif
    }
#ifdef FLASH_CLAMP
    if(auto v=std::getenv("DS_CPU_HINT"))
        printf("CPU worker hint validated minimum=%s workers=%d\n",v,workers);
#endif
    const bool wide=std::getenv("DS_WIDE");
#ifdef FLASH_SPARK
    std::unique_ptr<spark::Engine> draft;
    if(auto p=std::getenv("DS_SPARK")){
        if(auto v=std::getenv("DS_SPARK_PROJECTION")){
            int mode=std::stoi(v);
            spark_gpu::projection(mode);
            printf("draft projection mode=%d\n",mode);
        }
        require(verifier && wide && std::getenv("DS_REUSE_PROMPT"),"draft workspace configuration");
        Model weights(p,Model::Role::DSpark);
        spark::Layout format(weights);
        draft=std::make_unique<spark::Engine>(run,format,true);
        if(auto w=std::getenv("DS_SPARK_GROUP")){
            draft->grouped=std::stoi(w);
            require(draft->grouped>=0 && draft->grouped<4,"draft group mode");
            printf("draft group mode=%d\n",draft->grouped);
        }
        verifier->head=draft.get();
        verifier->short_tail=std::getenv("DS_SHORT_TAIL");
        if(verifier->short_tail)printf("bounded draft tail enabled\n");
        verifier->trace=std::getenv("DS_ANALYZE");
        verifier->early_moves=std::getenv("DS_DRAFT_COMMIT");
        printf("early target placement=%d\n",int(verifier->early_moves));
        if(auto v=std::getenv("DS_SPARK_GAP")){
            float gap=std::stof(v);
            require(std::isfinite(gap) && gap>=0.f && gap<=100.f,"invalid draft confidence");
            verifier->threshold=gap;
            if(auto prices=std::getenv("DS_DRAFT_COSTS")){
                require(std::getenv("DS_SPARK_WALK") && gap>0,"draft costs need a stopping walk");
                verifier->policy.configure(prices);
                if(auto sampled=std::getenv("DS_SAMPLED_DRAFT_COSTS")){
                    verifier->sampled_policy.configure(sampled);
                    printf("sampled draft costs=%s\n",sampled);
                }
                printf("draft costs=%s\n",prices);
            }
            if(auto w=std::getenv("DS_SPARK_WALK")){
                int kind=std::stoi(w);
                require(kind==5 || kind==7,"draft walk mode");
                draft->walk_mode=kind;draft->walk_threshold=gap;
                printf("draft walk mode=%d\n",kind);
            }
            printf("draft confidence minimum=%.4f\n",gap);
        }
    }
#else
    require(!std::getenv("DS_SPARK"),"DSpark requires worker-spark");
#endif
    PromptRunner batch(run,wide?16384:6144,wide?gpu:0);
#ifdef FLASH_SPARK
    if(draft)for(int r=0;r<2;r++)batch.part[r]->arena->borrow_draft(
        draft->slots[r],*draft->mirror,spark::routed_bytes/2);
#endif
    batch.prefetch=std::getenv("DS_PREFETCH")!=nullptr;
    if(auto readers=std::getenv("DS_PROMPT_READERS")){
        int count=std::stoi(readers);
        batch.prompt_reads=std::make_unique<PromptReads>(run.eng,count);
        printf("Engram prompt readers=%d\n",count);
    }
    if(std::getenv("DS_MATRIX")){
        for(int l:{0,2,20})causal(*batch.part[0],l);
        for(auto& d:batch.part)d->p.mode=3;
    }
    if(std::getenv("DS_UPLOAD")){
        int size=std::stoi(std::getenv("DS_UPLOAD"));
        for(int r=0;r<2;r++)batch.part[r]->upload=std::make_unique<Upload>(r,size);
    }
    if(std::getenv("DS_ROUTE_CHECK"))for(auto& d:batch.part)route_check(*d);
    if(auto modes=std::getenv("DS_ROUTE")){
        int flags=std::stoi(modes);
        require(flags>=0 && flags<1024,"router flags");
        for(auto& d:batch.part){d->p.mode|=(flags&3)<<2;d->c.route_opt=flags>>2;}
    }
    std::unique_ptr<AssistStore> reuse;
    Dynamic source("build/fixtures/order",gpu,policy);
    if(std::getenv("DS_DECODE_BALANCE")){
        require(verifier && workers==28 && layout==7 && layer_moves && !std::getenv("DS_TRACE_ROUTES"),
                "decode balance configuration");
        std::ifstream order("build/fixtures/order");
        source.heat.initialize_prior(order);

    }
    ResidentPrompt grouped{source};
    source.load(run);
    if(std::getenv("DS_ENGRAM_RANDOM")){
        model.random_access();
        printf("Engram random access advice enabled\n");
    }
    auto monitor=run.watch.start();
    if(std::getenv("DS_VERIFY")){
        printf("configuration serial\n");
        auto expected=trial(run,source,workers);
        for(int count:{24,44,workers}){
            for(int r=0;r<2;r++){
                run.cpu[r].reset();
                run.cpu[r]=std::make_unique<Team>(r,count/2,run.c[r]->lut.data(),layout);
            }
            require(trial(run,source,count)==expected,"worker-count mismatch");
        }
        run.pipeline=true;
        printf("configuration pipelined\n");
        require(trial(run,source,workers)==expected,"pipelined mismatch");
        run.async_rows=true;
        printf("configuration pipelined-async\n");
        require(trial(run,source,workers)==expected,"prefetch mismatch");
        run.helper=std::make_unique<Partner>();
        printf("configuration concurrent-async\n");
        require(trial(run,source,workers)==expected,"concurrent mismatch");
        run.async_rows=false;
        printf("configuration concurrent\n");
        require(trial(run,source,workers)==expected,"concurrent mismatch");
        run.helper.reset();
    }
    run.pipeline=true;
    run.helper=std::make_unique<Partner>();
    run.async_rows=true;
    source.transfers=std::make_unique<Movement>(run,source,policy.limit);
    if(auto override_mode=std::getenv("DS_MODE")){
        int mode=std::stoi(override_mode);
        require(mode>=0 && (mode<4096 || mode==81303 || mode==474519) && (!(mode&8) || (mode&3)==3),"invalid decode mode");
        for(int r=0;r<2;r++){
            auto& c=*run.c[r];
            if(mode&7)c.prepare_link(*run.c[1-r]);
            if(mode&1)require(c.peer_state,"selected mode requires peer access");
            if(mode&8)c.capture_routes();
            c.mode=mode;
        }
        printf("decode mode=%d prefetch=%d\n",mode,int(batch.prefetch));
    }
    if(auto v=std::getenv("DS_DISPATCH")){
        run.dispatch=std::stoi(v);
        require(run.dispatch>=0 && run.dispatch<=7,"dispatch mode");
    }
    int wait_hint=std::getenv("DS_HINT_SPINS")?std::stoi(std::getenv("DS_HINT_SPINS")):8192;
    int down_kib=std::getenv("DS_DOWN_KIB")?std::stoi(std::getenv("DS_DOWN_KIB")):0;
    int decode_hint=wait_hint;
    if(auto v=std::getenv("DS_DECODE_HINT_SPINS"))decode_hint=std::stoi(v);
    for(auto& team:run.cpu)team->configure_hint(decode_hint,down_kib);
    if(auto v=std::getenv("DS_SPINS")){
        int n=std::stoi(v);
        require(n>=0 && n<=65536,"pause limit");
        for(auto& t:run.cpu)t->set_spins(n);
    }
    if(auto v=std::getenv("DS_COMPLETION_MODE")){
        int n=std::stoi(v);
        require(n>=0 && n<=3,"completion mode");
        if(n)for(auto& c:run.c){
            c->init_completion();
            c->sync_opt=n;
        }
    }
    printf("dispatch=%d completion=%d routing=%d prompt_mode=%d\n",
           run.dispatch,run.c[0]->sync_opt,run.c[0]->route_opt,batch.part[0]->p.mode);
    if(auto v=std::getenv("DS_LEAD")){
        int flags=std::stoi(v);
        require(flags>=0 && flags<32 && run.dispatch==7 && !std::getenv("DS_SCHEDULE") &&
            !std::getenv("DS_AFTER_SUITE") && !std::getenv("DS_ADAPTIVE"),"incompatible schedule");
        run.parallel_submit=flags&8;
        run.wake_ahead=flags&1;
        run.share_ahead=flags&2;
        if(run.share_ahead && !run.c[0]->completed)run.c[0]->init_completion();
        if(flags&4){
            for(auto& c:run.c)c->setup_exchange();
            run.exchange=1;
        }
        if(flags&16){
            require(run.share_ahead && run.exchange==1 && (run.c[0]->mode&3)==3 &&
                    (run.c[1]->mode&3)==3,"asynchronous gather requires mapped peer routing and shared overlap");
            if(!run.c[1]->completed)run.c[1]->init_completion();
            run.exchange=7;
        }
    }
    if(auto v=std::getenv("DS_CONTINUOUS")){
        run.continuous=std::stoi(v);
        require(run.continuous>=1 && run.continuous<=4 && run.exchange==7 &&
            (run.c[0]->mode&32)==0,"invalid continuous mode");
        printf("continuous producers mode=%d\n",run.continuous);
    }
    run.disarm_on_hit=std::getenv("DS_DISARM")!=nullptr;
#ifdef FLASH_TIMED_WAKE
    if(auto v=std::getenv("DS_WAKE_CLOCKS")){
        int cycles=std::stoi(v);
        for(auto& team:run.cpu)team->configure_timer(cycles,0);
        printf("host wake timer=%d cycles\n",cycles);
    }
#endif
    printf("host hints spins=%d down_kib=%d release_on_hit=%d\n",decode_hint,down_kib,int(run.disarm_on_hit));
    bool direct=false;
    if(std::getenv("DS_DIRECT_MOVES")){
        require(!std::getenv("DS_ADAPTIVE"),"register once");
        direct=source.transfers->register_pools();
        if(direct){
            source.transfers->check_direct();
            source.transfers->use_direct(true);
            if(wide && !batch.part[0]->upload && batch.part[0]->arena->draft){
                for(int r=0;r<2;r++)batch.part[r]->pipe=std::make_unique<PromptPipe>(r);
                printf("prefill: direct ring depth=8 per rank\n");
            }
        }
    }
#ifdef FLASH_SPLIT_DOWN
    if(auto v=std::getenv("DS_SPLIT_ROWS")){
        run.gpu_rows=std::stoi(v);
        if(auto s=std::getenv("DS_SPLIT_MIN"))run.minimum=std::stoi(s);
        require(run.minimum>=1 && run.minimum<=chosen && run.gpu_rows>=8 &&
                run.gpu_rows<=hidden && !(run.gpu_rows%8),"split configuration");
        require(direct && run.exchange==7 && run.parallel_submit && !run.continuous &&
                !std::getenv("DS_LOOKUP") && !std::getenv("DS_SCHEDULE"),"split needs direct scalar schedule");
        for(int r=0;r<2;r++){
            require(run.c[r]->direct() && (run.c[r]->mode&4) && run.c[r]->mapped_cold,"split mappings");
            run.tail[r]=std::make_unique<SplitDown>(r);
        }
        printf("split GPU rows=%d minimum=%d\n",run.gpu_rows,run.minimum);
    }
#endif
    printf("placement min_gain=%.2f relative=%.2f limit=%d parallel=%d wake=%d share=%d exchange=%d direct=%d\n",
           policy.min_gain,policy.relative,policy.limit,int(run.parallel_submit),int(run.wake_ahead),
           int(run.share_ahead),run.exchange,int(direct));
    for(auto& card:run.c){
        card->select();
        size_t free=0,total=0;
        HIP_OK(hipMemGetInfo(&free,&total));
        printf("resident rank=%d available=%.3f GiB\n",card->card,free/double(GiB));
        require(free>(256ull<<20),"post-registration VRAM reserve");
    }
    auto path=std::getenv("DS_TRACE_ROUTES");
    if(path)source.record.reserve(16*1024*1024);
    if(std::getenv("DS_MOVES")){
        printf("configuration fixed\n");
        auto ref=trial(run,source,workers);
        source.active=true;
        int rounds=std::getenv("DS_LINKS")?1:3;
        for(int i=0;i<rounds;i++){
            double wait=source.transfers->waited;
            long moves=source.transfers->moved;
            printf("configuration moving pass=%d\n",i+1);
            require(trial(run,source,workers)==ref,"movement changed output");
            source.transfers->commit();source.note(65535);
            printf("movement swaps=%ld blocked_s=%.6f\n",source.transfers->moved-moves,source.transfers->waited-wait);
        }
    }
    if(std::getenv("DS_LINKS"))check_links(run,source,workers);
    source.active=true;
    if(std::getenv("DS_CONTEXT"))verify_context(batch,grouped);
    if(std::getenv("DS_LONG_CONTEXT"))verify_context(batch,grouped,flash256::capacity);
    if(std::getenv("DS_TRANSFERS"))test_transfers(batch,grouped);
    if(std::getenv("DS_WIDE_CHECK"))compare_wide(batch,grouped);
    if(std::getenv("DS_ADAPTIVE"))adaptive_probe(run,source,workers);
    if(std::getenv("DS_SCHEDULE"))schedule_probe(run,source,workers);
    std::unique_ptr<PrefixCache> prefix;
    std::unique_ptr<KnownRows> known;
    if(std::getenv("DS_PREFIX")){
        require(verifier && reset_heat && !path,"prefix configuration");
        prefix=std::make_unique<PrefixCache>(run);
        if(std::getenv("DS_TURN_MARKERS"))verifier->chat_cache=prefix.get();
#ifdef FLASH_SPARK
        if(run.reader && verifier->head && (run.c[0]->mode&256) && (run.c[1]->mode&256))
            known=std::make_unique<KnownRows>(run);
#endif
    }
    // The prompt team sleeps during generation. A short turn with
    // a reused prefix can spend four extra cores to reduce latency.
    std::unique_ptr<Team> prompt_team[2];
    if(std::getenv("DS_DECODE_BALANCE")){
        require(known && verifier && direct,"staging requires registered pools and cached rows");
        verifier->balance_workers();
        known->enable_staging(*verifier);
        for(int r=0;r<2;r++){
            auto& t=prompt_team[r];
            t=std::make_unique<Team>(r,16,run.c[r]->lut.data(),layout);
            t->configure_hint(wait_hint,down_kib);
            t->set_spins(256);
#ifdef FLASH_PAIR_ROWS
            t->configure_pairs(7);
#endif
        }
        printf("balanced decode workers=%d cached append=32 scratch experts=2 per rank\n",workers);
    }
    auto switch_team=[&](){
        for(int r=0;r<2;r++){
            run.cpu[r]->drain();
            run.cpu[r].swap(prompt_team[r]);
        }
    };
    std::unique_ptr<Vision> vision;
    if(auto name=std::getenv("REDGUM_VISION")){
        require(batch.part[0]->arena && batch.part[0]->arena->fixed>=vit::workspace_bytes &&
                (batch.part[0]->p.mode&4) && run.c[0]->layer[0].router_bf,"unsupported vision profile");
        vision=std::make_unique<Vision>(name);
        run.eng.enable_vision();
    }

    std::string line;
    StageTiming generation;
    const bool analyze=std::getenv("DS_ANALYZE")!=nullptr;
#ifdef FLASH_CLAMP
    // Use the selected spare physical cores only during generation.
    // Restore each producer before any following prompt starts its readers.
    int producer_mode=0;
    cpu_set_t producer_mask[2]{};
    HintAttr producer_attr[2]{};
    if(auto text=std::getenv("DS_PRODUCERS")){
        producer_mode=std::stoi(text);
        require((producer_mode==4 || producer_mode==5) && (workers==28 || workers==32) &&
                layout==7 && run.helper,"unexpected producer placement");
        run.both([&](int r){
            require(!sched_getaffinity(0,sizeof(cpu_set_t),producer_mask+r),"producer affinity");
            require(!syscall(SYS_sched_getattr,0,producer_attr+r,sizeof(HintAttr),0u),"producer attributes");
        },false);
        printf("decode producer placement=%d hint=1024\n",producer_mode);
    }
    auto place_producers=[&](bool active){
        if(!producer_mode)return;
        run.both([&](int r){
            cpu_set_t mask=producer_mask[r];
            if(active){
                int core=cpu_of(r*24+(producer_mode==4?14:2));
                require(CPU_ISSET(core,&mask),"unavailable producer CPU");
                CPU_ZERO(&mask);CPU_SET(core,&mask);
            }
            require(!sched_setaffinity(0,sizeof(mask),&mask),"set producer mask");
            require(worker_hint(active?1024:producer_attr[r].low),"producer scheduler hint");
            cpu_set_t current;
            require(!sched_getaffinity(0,sizeof(current),&current) && CPU_EQUAL(&current,&mask),
                    "producer mask mismatch");
        },false);
    };
#endif
    // A fallback to unregistered RAM cannot lend the prompt ring.
    // Leave the ordinary placement and fallback path intact in that case.
    if(std::getenv("DS_KEEP_ASSIST") && direct && verifier && wide &&
       batch.part[0]->pipe && batch.part[1]->pipe &&
       batch.part[0]->arena->reuse && batch.part[1]->arena->reuse){
        reuse=std::make_unique<AssistStore>();
        for(int r=0;r<2;r++){
            auto& d=*batch.part[r];
            require(d.arena && d.arena->reuse && d.pipe,"assist storage unavailable");
            reuse->add(r,d.arena->base,d.arena->fixed);
            reuse->add(r,d.p.weights,32*1024*1024*sizeof(u16));
            reuse->add(r,d.p.idx,64*sizeof(ds::Index));
            reuse->add(r,d.stage,Resident::stride);
            d.pipe->lend(r,*reuse);
            if(std::getenv("DS_LEND_HISTORY")){
                // WANGA_SPEED_11: include the second half of a 512K pool.
                const bool all=wanga::func(7) && wanga::speed(11);
                reuse->extend(r,run.c[r]->layer,all?history_capacity():flash256::capacity);
            }
        }
        reuse->reset();
        printf("temporary expert slots per card=%d\n",reuse->size());
    }
    bool retained=false;
    bool after_suite=false;
    size_t boundary=0;
    std::unique_ptr<Sequences> streams;
    if(enabled_option("REDGUM_CONCURRENT")){
        require(verifier && prefix && known && reuse,"concurrent profile");
        streams=std::make_unique<Sequences>(run,*verifier,known.get(),std::move(prefix));
    }
    fprintf(out,"ready\n");fflush(out);
    bool generating=false,greedy_mode=false;
    // Experts may use the part of the pool that no context needs.
    const bool partial=streams && wanga::func(7);
    auto borrow=[&](bool lend,bool resume){
        if(resume)reuse->resume(&source.heat);
        else reuse->reset(lend?&source.heat:nullptr);
        if(lend && partial)streams->hold(*reuse);
    };
    auto drain=[&]{
        if(!generating)return;
        generating=false;
#ifdef FLASH_CLAMP
        place_producers(false);
#endif
        if(reuse && greedy_mode){
            source.transfers->commit();
            source.transfers->cache=nullptr;
            source.heat.recurrence(false);
            source.heat.configure(policy);
            verifier->use_store(nullptr,nullptr);
            verifier->report_splits();
            printf("assist reuse hits=%ld uploads=%ld local=%ld fallback=%ld\n",
                    reuse->hits,reuse->uploads,reuse->saved,reuse->overflow);
            // The permanent map owns no references after commit. Keep
            // immutable copies only while the same full loan is valid.
            if(!retained)reuse->reset();
        }
        source.layer_moves=false;
        run.timing=nullptr;
    };
    auto decode_mode=[&](bool greedy,bool lend,bool bridge){
        // No code above this boundary consults DSpark routed weights.
        // This includes cancellation, prompt-only chunks and exact hits.
        if(streams)batch.restore_draft();
        if(generating && greedy==greedy_mode)return;
        drain();
        generating=true;
        greedy_mode=greedy;
        source.layer_moves=layer_moves;
        if(analyze && !after_suite)run.timing=&generation;
#ifdef FLASH_CLAMP
        place_producers(true);
#endif
        if(reuse && greedy){
            bool eligible=lend;
            retained=eligible && reuse->extended();
            borrow(eligible,retained && bridge);
            printf("generation temporary slots=%d\n",reuse->size());
            verifier->use_store(reuse.get(),&source.heat);
            Policy generation_policy=policy;
            generation_policy.min_gain=4.15f;
            source.heat.recurrence(true);
            source.heat.configure(generation_policy);
            source.transfers->cache=reuse.get();
        }
    };
    auto finish=[&](Sequences::Job& job,PrefixCache* prefix){
        int n=job.length(),emitted=job.emitted,reused=job.reused;
        auto& first=job.first;
        auto& begin=job.begin;
        auto& proposals=job.proposals;
        drain();
        const auto moves=job.moves;
        const auto wait=job.wait;
        double prompt=std::chrono::duration<double>(first-begin).count();
        double decode=std::chrono::duration<double>(Clock::now()-first).count();
        if(streams)streams->release_prefix(job,false);
        else if(prefix)prefix->finish(n);
        fprintf(out,"time %.9f %.9f %d\n",prompt,decode,reused);fflush(out);
        printf("moves=%ld wait=%.6f hits=%.2f%%\n",source.transfers->moved-moves,source.transfers->waited-wait,
               100.*source.hits/std::max(1L,source.evaluated));
        if(proposals.early || proposals.late)
            printf("draft_moves early=%d late=%d weights=%d\n",proposals.early,proposals.late,proposals.swapped);
        if(proposals.drafting)printf("%sdraft calls=%d elapsed=%.6f\n",after_suite?"quality_":"",
                                     proposals.calls+proposals.skipped,proposals.drafting);
        if(verifier)printf("%slookup calls=%d proposed=%d kept=%d seconds=%.6f\n",
            after_suite?"quality_":"",proposals.calls,proposals.offered,proposals.accepted,proposals.elapsed);
        if(after_suite)printf("quality_");
        printf("request n=%d out=%d pp=%.2f tg=%.2f ms_stage",n,emitted,(n-reused)/prompt,(emitted-1)/decode);
        for(double v:run.times)printf(" %.3f",v/(n+emitted-1));
        printf("\n");
        if(streams)job=Sequences::Job{};
    };
    // A command runs one bounded prefill slice or one verified draft
    // group. The original synchronous protocol remains available.
    auto single_prefix=std::move(prefix);
    const bool sampled_spec=verifier && verifier->head &&
        (!std::getenv("REDGUM_SAMPLED_SPEC") || enabled_option("REDGUM_SAMPLED_SPEC"));
    const bool paired_drafts=streams && spark::paired_drafts_enabled();
    std::unique_ptr<Parking> parking;
    if(wanga::func(13)){
        require(reuse && draft,"WANGA_FUNC_13 needs the release profile");
        parking=std::make_unique<Parking>(run,source,*draft);
    }
    while(std::getline(std::cin,line)){
        if(parking && line=="park"){
            require(!parking->parked && (!streams || std::none_of(std::begin(streams->jobs),std::end(streams->jobs),
                [](auto& j){return j.active;})),"park while busy");
            drain();
            batch.discard_ahead();
            source.transfers->commit();
            parking->park();
            fprintf(out,"parked\n");fflush(out);
            continue;
        }
        if(parking && line=="unpark"){
            require(parking->parked,"not parked");
            parking->unpark();
            for(auto& d:batch.part)d->arena->end_loan();
            fprintf(out,"ready\n");fflush(out);
            continue;
        }
        require(!parking || !parking->parked,"command while parked");
        if(line=="quality" && std::getenv("DS_EXTRA_CHECKS") && !after_suite){
            source.transfers->commit();
            boundary=source.record.size();
            after_suite=true;
            fprintf(out,"after suite\n");fflush(out);
            continue;
        }
        if(line=="quit")break;
        if(line=="clear_prefix"){
            retained=false;
            if(single_prefix)single_prefix->clear();
            continue;
        }
        if(line=="probe" && std::getenv("DS_AFTER_SUITE")){
            schedule_probe(run,source,workers);
            fprintf(out,"probe done\n");fflush(out);
            break;
        }
        std::istringstream in(line);
        if(streams && line.starts_with("copy ")){
            int from=0,to=0,base=0,extent=0,move=0;
            std::string command;
            require(bool(in>>command>>from>>to>>base>>extent>>move),"copy command");
            retained=false;
            drain();
            batch.discard_ahead();
            source.transfers->commit();
            streams->copy(from,to,base,extent,move!=0);
            fprintf(out,"copied %d\n",to);fflush(out);
            continue;
        }
        if(streams && line.starts_with("group ")){
            int count=0,budget=0,ids[4]{};
            std::string command;
            require(bool(in>>command>>count>>budget) && count>=2 && count<=4,"group command");
            for(int i=0;i<count;i++)require(bool(in>>ids[i]),"group id");
            decode_mode(true,partial || streams->lendable(),false);
            // Optional lab policy supplied by the local scheduler, never by HTTP.
            Policy normal=policy;
            normal.min_gain=4.15f;
            auto packed=normal;
            int stagger=0,first=4,second=6,limit=2;
            if(count==4 && budget==4){
                // Pair two clients' CPU work with the others' attention.
                // A longer popularity window reduces placement churn.
                stagger=1;first=6;second=9;packed.decay=.995f;
            }
            bool paired=paired_drafts && count==2 && budget==2;
            if(in>>stagger){
                paired=false;
                require(bool(in>>first>>second>>limit>>packed.decay>>packed.min_gain) &&
                        (stagger==0 || stagger==1) && packed.decay>=.9f && packed.decay<1.f &&
                        packed.min_gain>=0 && packed.min_gain<=100,"group placement policy");
            }
            if(paired && !sampled_spec){
                for(int i=0;i<count;i++){
                    require(ids[i]>=0 && ids[i]<4,"invalid paired slot");
                    if(streams->jobs[ids[i]].temp)paired=false;
                }
            }
            if(paired){
                budget=6;first=5;second=8;packed.decay=.995f;
            }
            verifier->tune_batch(stagger,first,second,limit);
            source.heat.configure(packed);
            streams->step(source,std::span(ids,count),budget,sample_logits,paired);
            source.heat.configure(normal);
            for(int i=0;i<count;i++){
                int id=ids[i];
                auto& j=streams->jobs[id];
                fprintf(out,"tokens %d",id);
                do{
                    j.last=j.proposals.pop();
                    fprintf(out," %d",j.last);
                    if(++j.emitted%128==0)source.guard.check();
                }while(j.proposals.queued());
                fprintf(out,"\n");
                if(j.emitted==j.limit || j.last==1){
                    auto* cache=streams->bind(id,false);
                    finish(j,cache);
                }
            }
            fflush(out);
            continue;
        }
        int slot=0,base=0,extent=0,keep=1,chunk=flash256::capacity;
        std::string op="begin";
        if(streams){
            require(bool(in>>op>>slot) && slot>=0 && slot<4,"stream command");
            require(op=="begin" || op=="advance" || op=="cancel","stream verb");
            if(op=="begin")require(bool(in>>base>>extent>>keep),"stream start");
            if(op!="cancel")require(bool(in>>chunk) && chunk>=256 &&
                        chunk<=flash256::capacity && chunk%128==0,"prefill slice");
        }
        Sequences::Job single;
        auto& job=streams?streams->jobs[slot]:single;
        const bool opening=op=="begin";
        const bool cancelling=op=="cancel";
        auto& max_tokens=job.limit;
        auto& temp=job.temp;
        auto& p=job.top_p;
        auto& rng=job.rng;
        auto& best=job.best;
        auto& images=job.images;
        auto& reused=job.reused;
        auto& begin=job.begin;
        auto& first=job.first;
        auto& emitted=job.emitted;
        auto& proposals=job.proposals;
        if(opening){
            int n,limit;
            float temperature,top;
            uint64_t seed;
            require(bool(in>>n>>limit>>temperature>>top>>seed) && n>0 && limit>0 && n<=flash256::capacity &&
                    limit<=flash256::capacity-n && temperature>=0 && temperature<=2 && top>0 && top<=1,"IPC request");
            drain();
            batch.discard_ahead();
            if(streams)streams->admit(slot,base,extent,n,limit,keep!=0);
            temp=temperature;p=top;max_tokens=limit;rng.seed(seed);
            job.ids.resize(n);
        }
        PrefixCache* prefix=streams?streams->bind(slot,opening):single_prefix.get();
        if(cancelling){
            batch.discard_ahead();
            drain();
            source.transfers->commit();
            const int kept=streams->release_prefix(job,true);
            job=Sequences::Job{};
            fprintf(out,"cancelled %d %d\n",slot,kept);fflush(out);
            continue;
        }
        if(opening){
            source.transfers->commit();
            source.note(65534);
            source.hits=0;source.evaluated=0;
            job.moves=source.transfers->moved;
            job.wait=source.transfers->waited;
            run.tokens.clear();
            std::fill_n(run.hist,7,0);
            std::fill_n(run.times,6,0.);
            source.guard.check();
            begin=Clock::now();
            for(int& id:job.ids)require(bool(in>>id) && id>=0 && id<129280,"missing input");
            int count=0;
            if(in>>count){
                require(vision && count>0 && count<=8,"vision request");
                retained=false;
                auto& d=*batch.part[0];
                d.c.sync();
                vision->read(images,in,std::cin,out,job.ids,count,d.c,d.arena->base);
            }
            reused=prefix?prefix->begin(job.ids,max_tokens,best,images.identity,images.end):0;
            if(reset_heat)source.heat.retain(reused>=2048 && job.length()-reused<=150?.85f:0.f);
        }
        const bool allow_lending=!streams || streams->lendable();
        auto may_lend=[&](int n){
            return partial || (allow_lending && AssistStore::fits(n,max_tokens,prefix && prefix->protects_history()));
        };
        bool bridge=false;
        if(!job.decoding){
            drain();
            const bool carry=reset_heat && reused>=2048 && job.length()-reused<=150;
            const bool previous=retained;
            retained=false;
            int n=std::min(job.length(),(int(run.tokens.size())&~1)+chunk);
            auto ids=std::span<const int>(job.ids).first(n);
            int start=int(run.tokens.size());
            if(start<n){
                auto alone=[&]{
                    return !streams || std::none_of(std::begin(streams->jobs),std::end(streams->jobs),
                               [&](auto& peer){return peer.active && &peer!=&job;});
                };
                if(images.end>start){
                    // A reused prefix can end on an odd text position.
                    if((start&1) && wanga::func(6) && !images.flags[start]){run.step(ids[start],source,false);start++;}
                    require(!(start&1),"partial vision history");
                    best=batch.forward(ids,grouped,start,prefix,&images,n<job.length());
                }else if(prefix && !prefix->replays(start) && n==job.length() &&
                         (n-start<=150 || (!start && known && n<256))){
                    // Fresh prompts below the batched prefill minimum can
                    // also use known rows. Keep the cached suffix cutoff.
                    auto rows=std::span<const int>(ids).subspan(start);
#ifdef FLASH_CLAMP
                    place_producers(true);
#endif
                    bool boost=reused>0 && prompt_team[0];
                    if(boost)switch_team();
                    source.layer_moves=layer_moves;
                    // A new solo prompt can use spare expert slots across
                    // its own slices. Start empty even after a short turn.
                    const bool fresh=!start && !reused && prompt_team[0] && alone();
                    const bool share=known && reuse && rows.size()>=7 &&
                                     (fresh || (boost && carry && temp==0));
                    if(share){
                        require(!source.transfers->cache && !known->borrowed,"append scratch already in use");
                        bool lend=may_lend(n);
                        bridge=lend && reuse->extended();
                        borrow(lend,bridge && previous && !fresh);
                        known->borrowed=reuse.get();
                    }
                    while(known && rows.size()>=7){
                        // Keep both groups occupied when closing a short turn.
                        int n=std::min<int>(12,rows.size());
                        if(rows.size()>=14 && rows.size()<=24)n=int(rows.size()/2);
                        // Check the memory margin and stop flag before
                        // crossing the next 128-token boundary.
                        if(run.tokens.size()/128!=(run.tokens.size()+n)/128)source.guard.check();
                        best=known->append(source,rows.first(n),n==int(rows.size()));
                        rows=rows.subspan(n);
                    }
                    if(share){
                        // Each append drains the compute streams and both host
                        // teams. Placement uses separate buffers during prompts.
                        known->borrowed=nullptr;
                        if(!bridge)reuse->reset();
                    }
                    if(!rows.empty())best=verifier->append(run,source,rows);
                    if(boost)switch_team();
                    source.layer_moves=false;
#ifdef FLASH_CLAMP
                    place_producers(false);
#endif
                }else if(n>=256){
                    if(start&1){run.step(ids[start],source,false);start++;}
                    std::span<const int> next;
                    if(streams && job.length()-n>150 && chunk==batch.capacity && alone())
                        next=job.ids;
                    best=batch.forward(ids,grouped,start,prefix,nullptr,n<job.length(),next);
                }else for(int i=start;i<n;i++){
                    best=run.step(ids[i],source,i+1==n);
                    if(i%128==127)source.guard.check();
                }
                if(prefix && n==job.length())prefix->snapshot(best);
            }
            if(n<job.length()){
                require(streams && int(run.tokens.size())==n,"prefill yield");
                fprintf(out,"prefill %d %d\n",slot,n);fflush(out);
                continue;
            }
            require(best>=0 && run.tokens==job.ids,"prompt boundary");
            source.note(65533);
            if(!carry && prompt_hold!=1.f)source.heat.retain(prompt_hold);
            job.decoding=true;
            first=Clock::now();
        }
        int n=job.length();
        const bool speculate=temp==0 || sampled_spec;
        decode_mode(speculate,may_lend(n),bridge);
        if(streams)fprintf(out,"tokens %d",slot);
        for(;;){
            bool verified=false;
            if(emitted){
                auto draw=[&](const float* left,const float* right,int peak){
                    return sample_logits(left,right,peak,temp,p,rng);
                };
                if(proposals.queued() || (verifier && speculate &&
                   verifier->attempt(proposals,run,source,job.last,max_tokens-emitted,{temp,p,rng},draw))){
                    best=proposals.pop();
                    verified=true;
                }else best=run.step(job.last,source,true);
                if(emitted%128==0)source.guard.check();
            }
            job.last=verified?best:sample_logits(run.c[0]->logits,run.c[1]->logits,best,temp,p,rng);
            emitted++;
            if(streams){
                fprintf(out," %d",job.last);
                if(job.last==1 || emitted==max_tokens || !proposals.queued())break;
            }else{
                fprintf(out,"%d\n",job.last);fflush(out);
                if(!std::getline(std::cin,line) || line=="stop")break;
                require(line=="next" && job.last!=1 && emitted<max_tokens,"IPC next");
            }
        }
        if(streams){
            fprintf(out,"\n");fflush(out);
            if(emitted<max_tokens && job.last!=1)continue;
        }
        finish(job,prefix);
    }
    drain();
    if(analyze){
        generation.dump();generation.summary();
        for(auto& team:run.cpu)team->report_arrivals();
    }
    if(path){
        FILE* trace=fopen(path,"wbx");
        require(trace,"trace open");
        size_t total=after_suite?boundary:source.record.size();
        auto n=fwrite(source.record.data(),sizeof(u16),total,trace);
        require(!fclose(trace) && n==total,"trace write");
        if(after_suite){
            auto aux=std::string(path)+".quality";
            FILE* extra=fopen(aux.c_str(),"wbx");
            require(extra,"quality trace open");
            auto remaining=source.record.size()-total;
            auto m=fwrite(source.record.data()+total,sizeof(u16),remaining,extra);
            require(!fclose(extra) && m==remaining,"quality trace write");
        }
        printf("route trace bytes=%zu\n",n*sizeof(u16));
    }
    fclose(out);
    source.transfers->commit();
    run.sync();
#ifdef FLASH_SPLIT_DOWN
    for(auto& t:run.tail)if(t){
        t->sync();
        printf("split rank=%d layers=%ld experts=%ld down_bytes=%zu\n",
               t->card,t->assisted_layers,t->assisted_experts,t->transfer_bytes);
    }
#endif
    source.transfers->unregister_pools();
}catch(const std::exception& e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}

