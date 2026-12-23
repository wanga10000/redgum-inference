#pragma once
#include "cpu_map.hpp"
#include "expert.hpp"
#ifdef FLASH_PAIR_ROWS
#include "paired_rows.hpp"
#endif
#include <atomic>
#include <chrono>
#include <thread>
#include <pthread.h>
#include <sched.h>
#ifdef FLASH_CLAMP
#include "worker_hint.hpp"
#endif
#ifdef FLASH_TIMED_WAKE
#include <x86intrin.h>
#include <cpuid.h>
#endif

namespace flash {
// Host rows of the down projection for partial expert offload.
// Zero leaves only gate and up projections on the CPU.
struct PartialDown {
    static constexpr int two=1536,three=1024;
    static constexpr bool valid(int jobs,int first){
        return (jobs==2 && (first==two || first==0)) ||
               (jobs==3 && (first==three || first==0));
    }
};

// A single producer publishes work for one rank and drains every worker
// before reusing storage. In grouped work each down projection waits
// for every row of its own gate packet. GPU readers wait for all gates.
class Team {
    using clock=std::chrono::steady_clock;
    struct alignas(64) Flag {std::atomic<u32> value{0};};
    const int rank,workers;
    const int layout;
    // Reference topology only. Cumulative partitions for one NUMA node, in 700ths.
    // Each node's workers 2, 3 and 6 take 104 parts. The other four take 97.
    static constexpr int boundary[]={0,97,194,298,402,499,596,700};
    bool weighted=false;
    std::atomic<int> spin_count{8192},hint_spins{8192};
    int down_kib=0;
    int part=hidden;
#ifdef FLASH_CLAMP
    unsigned utilization=0;
    std::atomic<bool> hint_failed{false};
#endif
#ifdef FLASH_SPLIT_DOWN
    int down_rows=hidden;
#endif
    alignas(64) std::atomic<u32> published{0};
    // Per-thread counters are written only just before processing a
    // real job. Read them only after the matching drain.
    struct alignas(64) Arrival {unsigned active=0,late=0,direct=0;};
    Arrival arrival[24];
    Flag ready[24],finished[24],started[24];
    std::thread threads[24];
    struct alignas(64) Activation {u16 v[mid];};
    struct alignas(64) Output {u16 v[hidden];};
    static constexpr int maximum=6*chosen;
    Activation inner[maximum];
    Output output[maximum];
    u16* destination=nullptr;
    // Grouped jobs have sparse destination slots, one per host expert.
    // Copy pointers before publishing so the caller can release its list.
    bool mapped_rows=false;
    u16* targets[maximum]{};
    u16* result_at(int i){
        if(mapped_rows)return targets[i];
        return destination?destination+i*hidden:output[i].v;
    }
    const u8* weights[maximum];
    const float* lut;
    const u16* input[maximum];
    int count;
    static constexpr u32 waking=1u<<31;
    u32 serial=0,hints=0;
#ifdef FLASH_TIMED_WAKE
    std::atomic<u32> timer{0};
    int delay_us=0;
    void monitor_hint(u32 old){
        auto cycles=timer.load(std::memory_order_relaxed);
        if(!cycles)return;
        // Monitor, then recheck. A submit between the last observation
        // and MONITORX cannot be lost. The outer wait loop tolerates
        // any early return. ECX bit 1 activates the bounded timeout.
        _mm_monitorx(&published,0,0);
        if(published.load(std::memory_order_acquire)==old)_mm_mwaitx(2,0xf0,cycles);
    }
#endif
    static void wait_for(Flag& f,u32 s){
        if(f.value.load(std::memory_order_acquire)==s)return;
        int spins=0;
        auto start=clock::now();
        while(f.value.load(std::memory_order_acquire)!=s){
            _mm_pause();
            if(++spins==8192){
                if(clock::now()-start>std::chrono::seconds(2) && f.value.load(std::memory_order_acquire)!=s)
                    std::terminate();
                spins=0;
            }
        }
    }
    void gates(int e,const Input<hidden>& x,int begin,int end){
        if(!(layout&2)){
            gate_up(weights[e],x,lut,inner[e].v,begin,end);
            return;
        }
        constexpr int stride=mx::Active::gate;
        for(int i=begin;i<end;i++)inner[e].v[i]=bf(dot(weights[e]+stride*i,x));
        for(int i=begin;i<end;i++){
            auto u=bf(dot(weights[e]+mx::Active::matrix+stride*i,x));
            inner[e].v[i]=activate(inner[e].v[i],u,lut);
        }
    }
#ifdef FLASH_PAIR_ROWS
#include "paired_team.inc"
#endif
    // In grouped verification keep three quarters of each projection
    // static. Workers on the same memory node divide the last quarter.
    // Tickets only assign disjoint rows. Publication, ready and finished
    // provide the ordering for inputs, intermediate results and outputs.
    Flag gate_ticket[2],down_ticket[2];
    bool share_rows=false;
    static constexpr bool immediate=false,reverse_first=true;
    int tracked=0;
    Flag gates_done[maximum];
    // A packet may have two inputs sharing weights. Both activations
    // have been written before crediting their common row range.
    struct Writer {
        Team& a;
        int packet=-1,rows=0;
        void flush(){
            if(rows){
                a.gates_done[packet].value.fetch_add(rows,std::memory_order_release);
                rows=0;
            }
        }
        void start(int i){
            if(i!=packet){flush();packet=i;}
        }
        void finish(int n){
            if(packet<a.tracked){
                rows+=n;
                if(a.immediate)flush();
            }
        }
    };
    void await_gate(int i,u32 serial,int& loaded,bool& all){
        if(all || loaded==i)return;
        if(i<tracked){
            wait_for(gates_done[i],mid);
        }else{
            for(int t=0;t<14;t++)wait_for(ready[t],serial);
            all=true;
        }
    }
    template<int half,int chunk,class Work>
    void partition(int id,Flag* queues,Work&& work){
        constexpr int prefix=half*3/4,tail=half-prefix;
        static_assert(tail%chunk==0);
        constexpr int chunks=tail/chunk;
        int local=id%7,node=id/7,offset=node*half;
        int lo=count*prefix*boundary[local]/700;
        int stop=count*prefix*boundary[local+1]/700;
        // Keep the static part of each warmed expert on the same L3
        // even when the actual route changes the number or order of jobs.
        if constexpr(half==mid/2 && chunk==16)if(reading){
            for(int j=0;j<count;j++)
                work(j,offset+prefix*boundary[local]/700,offset+prefix*boundary[local+1]/700);
            lo=stop;
        }
        while(lo<stop){
            int e=lo/prefix,hi=std::min(stop,(e+1)*prefix);
            work(e,offset+lo-e*prefix,offset+hi-e*prefix);
            lo=hi;
        }
        auto& ticket=queues[node].value;
        for(;;){
            int i=int(ticket.fetch_add(1,std::memory_order_relaxed));
            if(i>=count*chunks)break;
            int row=offset+prefix+(i%chunks)*chunk;
            work(i/chunks,row,row+chunk);
        }
    }
    template<bool paired_rows,class Work>void split_work(int id,Work&& work){
        if(reverse_first && tracked)id=id/7*7+(6-id%7);
        auto compute=[&]<int Rows,int Chunk>(){
            if constexpr(paired_rows)distribute<Rows/2,Chunk>(id,down_ticket,work);
            else partition<Rows/2,Chunk>(id,down_ticket,work);
        };
        switch(part){
            case 0: break;
            case PartialDown::three: compute.template operator()<PartialDown::three,32>();break;
            case PartialDown::two: compute.template operator()<PartialDown::two,32>();break;
            default: compute.template operator()<hidden,64>();break;
        }
    }
    void share(int id,u32 s){
        Writer writer{*this};
        Input<hidden> x;
        const u16* prepared=nullptr;
        partition<mid/2,16>(id,gate_ticket,[&](int e,int lo,int hi){
            writer.start(e);
            if(prepared!=input[e]){prepared=input[e];x.set(prepared);}
            gates(e,x,lo,hi);writer.finish(hi-lo);
        });
        writer.flush();
        ready[id].value.store(s,std::memory_order_release);
        int loaded=-1;bool all=false;
        Input<mid> temp;
        split_work<false>(id,[&](int e,int lo,int hi){
            auto* w=weights[e]+2*mx::Active::matrix;
            if(loaded!=e){
                int bytes=std::min(down_kib*1024,(hi-lo)*mx::Active::down);
                for(int k=0;k<bytes;k+=64)_mm_prefetch((const char*)w+lo*mx::Active::down+k,_MM_HINT_T1);
                await_gate(e,s,loaded,all);
                temp.set(inner[e].v);loaded=e;
            }
            down(w,temp,result_at(e),lo,hi);
        });
        finished[id].value.store(s,std::memory_order_release);
    }

#ifdef FLASH_PAIR_ROWS
    // Same division as share(), keeping two uses of the same
    // weights in one packet and accounting for the extra input.
    template<int half,int chunk,class Work>
    void distribute(int id,Flag* queues,Work&& work){
        constexpr int prefix=half*3/4;
        static_assert((half-prefix)%chunk==0);
        int chunks=(half-prefix)/chunk;
        int local=id%7,node=id/7,offset=node*half;
        for(int i=0;i<packet_count;i++){
            Packet q=packets[i];
            auto cut=[&](int t){
                if constexpr(half==mid/2 && chunk==16)if(reading)return offset+prefix*boundary[t]/700;
                int part=std::clamp(units*boundary[t]-q.base*700,0,q.units*700);
                return offset+prefix*part/(q.units*700);
            };
            int lo=cut(local),hi=cut(local+1);
            if(lo<hi)work(i,lo,hi);
        }
        auto& ticket=queues[node].value;
        for(;;){
            int i=int(ticket.fetch_add(1,std::memory_order_relaxed));
            if(i>=packet_count*chunks)break;
            int row=offset+prefix+(i%chunks)*chunk;
            work(i/chunks,row,row+chunk);
        }
    }
    void paired_rows(int id,u32 s){
        Writer writer{*this};
        Input<hidden> x,y;
        int prepared=-1;
        distribute<mid/2,16>(id,gate_ticket,[&](int i,int lo,int hi){
            int a=packets[i].a,b=packets[i].b;
            writer.start(i);
            if(i!=prepared){
                prepared=i;x.set(input[a]);if(b<count)y.set(input[b]);
            }
            if(b==count){gates(a,x,lo,hi);writer.finish(hi-lo);return;}
            constexpr int stride=mx::Active::gate;
            for(int r=lo;r<hi;r++){
                auto z=twins::project(weights[a]+stride*r,x,y);
                inner[a].v[r]=z.a;inner[b].v[r]=z.b;
            }
            for(int r=lo;r<hi;r++){
                auto u=twins::project(weights[a]+mx::Active::matrix+stride*r,x,y);
                inner[a].v[r]=activate(inner[a].v[r],u.a,lut);
                inner[b].v[r]=activate(inner[b].v[r],u.b,lut);
            }
            writer.finish(hi-lo);
        });
        writer.flush();
        ready[id].value.store(s,std::memory_order_release);
        int loaded=-1;bool all=false;
        Input<mid> p,q;
        split_work<true>(id,[&](int i,int lo,int hi){
            int a=packets[i].a,b=packets[i].b;
            auto w=weights[a]+2*mx::Active::matrix;
            if(loaded!=i){
                int bytes=std::min(down_kib*1024,(hi-lo)*mx::Active::down);
                for(int k=0;k<bytes;k+=64)_mm_prefetch((const char*)w+lo*mx::Active::down+k,_MM_HINT_T1);
                await_gate(i,s,loaded,all);
                p.set(inner[a].v);if(b<count)q.set(inner[b].v);loaded=i;
            }
            auto ya=result_at(a);
            if(b==count){down(w,p,ya,lo,hi);return;}
            auto yb=result_at(b);
            for(int r=lo;r<hi;r++){
                auto v=twins::project(w+r*mx::Active::down,p,q);
                ya[r]=v.a;yb[r]=v.b;
            }
        });
        finished[id].value.store(s,std::memory_order_release);
    }

#endif
    void process(int id,u32 s){
        if(share_rows){share(id,s);return;}
#ifdef FLASH_PAIR_ROWS
        if(packet_count){if(weighted)paired_rows(id,s);else paired(id,s);return;}
#endif
        Input<hidden> x;
        const u16* prepared=nullptr;
        // Each memory node owns a contiguous half of every matrix in
        // split mode. Down reads the complete gate vector from both nodes.
        int groups=1+(layout&1),per=workers/groups,local=id%per,node=id/per;
        int m=mid/groups,h=hidden/groups;
#ifdef FLASH_SPLIT_DOWN
        h=down_rows/groups;
#endif
        bool skew=weighted && per==7 && groups==2;
        auto cut=[&](int size,int i){
            return skew?size*boundary[i]/700:size*i/per;
        };
        int start=cut(count*m,local),end=cut(count*m,local+1);
        for(int j=start;j<end;){
            int e=j/m,last=std::min(end,(e+1)*m);
            // A verification batch can have several distinct activations.
            // Each worker transposes only the rows its own range consumes.
            if(prepared!=input[e]){prepared=input[e];x.set(prepared);}
            gates(e,x,j-e*m+node*m,last-e*m+node*m);
            j=last;
        }
        ready[id].value.store(s,std::memory_order_release);
        start=cut(count*h,local);end=cut(count*h,local+1);
        for(int j=start;j<end;){
            int e=j/h,last=std::min(end,(e+1)*h);
            int lo=((e*m+1)*per-1)/(count*m);
            int hi=((e+1)*m*per+count*m-1)/(count*m);
            // Wait for every writer whose discrete gate range intersects
            // this expert. The down and gate row counts round independently.
            if(skew){
                lo=0;hi=7;
                while(cut(count*m,lo+1)<=e*m)++lo;
                while(cut(count*m,hi-1)>=(e+1)*m)--hi;
            }
            if(down_kib){
                const u8* w=weights[e]+2*mx::Active::matrix+(j-e*h+node*h)*(mx::Active::down);
                int bytes=std::min(down_kib*1024,(last-j)*(mx::Active::down));
                for(int k=0;k<bytes;k+=64)_mm_prefetch((const char*)w+k,_MM_HINT_T1);
            }
            for(int g=0;g<groups;g++)
                for(int t=lo;t<hi;++t)wait_for(ready[g*per+t],s);
            Input<mid> temp;
            temp.set(inner[e].v);
            down(weights[e]+2*mx::Active::matrix,temp,result_at(e),j-e*h+node*h,last-e*h+node*h);
            j=last;
        }
        finished[id].value.store(s,std::memory_order_release);
    }
    // Predicted pointers and the real job occupy separate storage.
    // published starts the early reads. release_rows publishes either
    // the actual inputs or a cancellation once the GPU route is known.
    Flag release_rows;
    const u8* predicted[maximum]{};
    int reading=0;

    void read_gates(int id,u32 generation){
        const int local=id%7,node=id/7;
        if(local>=4)return;
        // A single worker brings both slices into the shared L3 on a
        // two-worker CCX. The fourth CCX has only one worker.
        int rows=reading==1?mid/2:mid/2*3/4;
        int budget=2*1024*1024;
        for(int j=0;j<reading;j++){
            for(int part=local;part<7;part+=4){
                int lo=rows*boundary[part]/700,hi=rows*boundary[part+1]/700;
                int offset=(node*mid/2+lo)*mx::Active::gate;
                for(int matrix=0;matrix<2;matrix++){
                    auto p=predicted[j]+offset+matrix*mx::Active::matrix;
                    int bytes=std::min(budget,(hi-lo)*mx::Active::gate);
                    for(int a=0;a<bytes;a+=4096){
                        if(release_rows.value.load(std::memory_order_acquire)==generation)return;
                        int end=std::min(a+4096,bytes);
                        for(int k=a;k<end;k+=64)
                            (void)*reinterpret_cast<const volatile u8*>(p+k);
                    }
                    budget-=bytes;
                    if(!budget)return;
                }
            }
        }
    }
    void await_rows(u32 generation){
        auto& start=release_rows.value;
        // Skip the attention wait once the local reads are done. The
        // optional wake hint starts a short spin before the real release.
        // If there is no hint, release or cancellation wakes us directly.
        auto seen=start.load(std::memory_order_acquire);
        while(seen!=generation){
            if(seen==(generation|waking)){
                for(int k=0;k<8192;k++){
                    if(start.load(std::memory_order_acquire)==generation)return;
                    _mm_pause();
                }
            }
            start.wait(seen,std::memory_order_acquire);
            seen=start.load(std::memory_order_acquire);
        }
    }
    void release(){
        release_rows.value.store(serial,std::memory_order_release);
        release_rows.value.notify_all();
    }
public:
    void read_ahead(int n,const u8* const* w){
        require(weighted && workers==14 && n>0 && n<=maximum && serial<waking-1,"expert read job");
        drain();
        std::copy_n(w,n,predicted);
        reading=n;
        published.store(++serial,std::memory_order_release);
        published.notify_all();
    }
private:
    void loop(int id){
        cpu_set_t mask;CPU_ZERO(&mask);
        // On the EPYC 7642 each group of three physical cores shares
        // an L3. Spread the first workers across all four groups on
        // each NUMA node before filling the second and third cores.
        int per=workers/2,local=id%per,node=rank*2+id/per;
        int index=local;
        if(layout&4)index=3*(local%4)+local/4;
        if(layout&8)index=12*local/per;
        CPU_SET(cpu_of(node*12+index),&mask);
        if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask))std::terminate();
#ifdef FLASH_CLAMP
        if(utilization && !worker_hint(utilization))hint_failed.store(true,std::memory_order_relaxed);
#endif
        started[id].value.store(1,std::memory_order_release);
        u32 seen=0;
        bool waited=false;
        while(true){
            auto next=published.load(std::memory_order_acquire);
            if(next==seen){
                // Stay responsive across short layer gaps, then sleep on a
                // futex until the next publication or shutdown.
                int spins=seen==waking?0:(seen&waking)?hint_spins.load(std::memory_order_relaxed):spin_count.load(std::memory_order_relaxed);
#ifdef FLASH_TIMED_WAKE
                if((seen&waking) && seen!=waking){
                    monitor_hint(seen);
                    next=published.load(std::memory_order_acquire);
                }
#endif
                for(int k=0;k<spins && next==seen;k++){
                    _mm_pause();
                    next=published.load(std::memory_order_acquire);
                }
                if(next==seen){published.wait(seen,std::memory_order_acquire);waited=true;continue;}
            }
            if(next==UINT32_MAX)return;
            if(!(next&waking)){
                if(!(seen&waking))arrival[id].direct++;
                else if(waited)arrival[id].late++;
                else arrival[id].active++;
                if(reading){
                    read_gates(id,next);
                    await_rows(next);
                    if(count)process(id,next);
                    else finished[id].value.store(next,std::memory_order_release);
                }else process(id,next);
            }
            waited=false;
            seen=next;
        }
    }
    void stop(){
        published.store(UINT32_MAX,std::memory_order_release);
        published.notify_all();
        for(auto& t:threads)if(t.joinable())t.join();
    }
public:
    // The producer may send a wake hint only between drained jobs.
    // Workers can skip any number of hints. A real serial is never
    // overwritten until every worker publishes its completion.
#ifdef FLASH_TIMED_WAKE
    void configure_timer(u32 cycles,int delay){
        require(cycles<=1500000 && delay>=0 && delay<=200,"timer bounds");
        unsigned a=0,b=0,c=0,d=0;
        require(!cycles || (__get_cpuid(0x80000001,&a,&b,&c,&d) && (c&(1u<<29))),"missing MWAITX");
        drain();
        timer.store(cycles,std::memory_order_relaxed);
        delay_us=delay;
    }
#endif
    void arm(){
        if(reading){
            if(release_rows.value.load(std::memory_order_relaxed)!=serial){
                release_rows.value.store(serial|waking,std::memory_order_release);
                release_rows.value.notify_all();
            }
            return;
        }
        drain();
#ifdef FLASH_TIMED_WAKE
        if(delay_us){
            auto deadline=clock::now()+std::chrono::microseconds(delay_us);
            while(clock::now()<deadline)_mm_pause();
        }
#endif
        if(++hints>=waking-1)hints=1;
        published.store(waking|hints,std::memory_order_release);
        published.notify_all();
    }
#ifdef FLASH_SPLIT_DOWN
    void wait_gates(){
        for(int i=0;i<workers;i++)wait_for(ready[i],serial);
    }
#endif
    void report_arrivals(){
        drain();
        unsigned active=0,late=0,direct=0;
        for(auto& v:arrival){active+=v.active;late+=v.late;direct+=v.direct;}
        printf("arrival rank=%d active=%u parked_after_hint=%u no_hint_seen=%u\n",rank,active,late,direct);
    }
    // Waking with sequence zero releases spinners after a GPU-only
    // assignment. Threads already parked can wait for the next arm.
    void disarm(){
        if(reading)drain();
        published.store(waking,std::memory_order_release);
    }
    int exchange_wait(int n){
        require(n>=0 && n<=65536,"verification hint");
        return hint_spins.exchange(n,std::memory_order_relaxed);
    }
    void configure_hint(int n,int kib){
        require(n>=0 && n<=65536 && kib>=0 && kib<=256,"host prefetch");
        drain();
        hint_spins.store(n,std::memory_order_relaxed);
        down_kib=kib;
    }
#ifdef FLASH_PAIR_ROWS
    void configure_pairs(int size){
        require(!size || (size>=4 && size<=8),"pair weight");
        drain();pair_units=size;
    }
#endif
    void set_spins(int n){spin_count.store(n,std::memory_order_relaxed);}
    Team(int r,int n,const float* table,int variant=0):rank(r),workers(n),layout(variant),lut(table){
        weighted=layout==7 && workers==14 && std::getenv("DS_WEIGHTED_ROWS")!=nullptr;
        require(layout>=0 && layout<12,"worker variant");
        require((r==0 || r==1) && n>=2 && n<=24 && !(n&1) && table,"worker setup");
#ifdef FLASH_CLAMP
        if(auto v=std::getenv("DS_CPU_HINT"))utilization=std::stoul(v);
        require(utilization<=1024,"worker hint bound");
#endif
        try{
            for(int i=0;i<n;i++)threads[i]=std::thread(&Team::loop,this,i);
            for(int i=0;i<n;i++)wait_for(started[i],1);
#ifdef FLASH_CLAMP
            require(!hint_failed.load(std::memory_order_relaxed),"scheduler hint readback");
#endif
        }catch(...){stop();throw;}
    }
    ~Team(){drain();stop();}
    void submit(int n,const u8* const* w,const u16* x,u16* dst=nullptr
#ifdef FLASH_SPLIT_DOWN
                ,int rows=hidden
#endif
                ){
        if(n<1 || n>chosen || !x || !w || serial>=waking-1)throw std::runtime_error("job arguments");
        drain();
#ifdef FLASH_SPLIT_DOWN
        require(rows>=0 && rows<=hidden && !(rows%8),"split row count");
        down_rows=rows;
#endif
#ifdef FLASH_PAIR_ROWS
        packet_count=0;
#endif
        share_rows=false;
        mapped_rows=false;destination=dst;
        for(int j=0;j<n;j++){
            if(!w[j])throw std::runtime_error("null weight");
            weights[j]=w[j];input[j]=x;
        }
        count=n;
        published.store(++serial,std::memory_order_release);
        published.notify_all();
    }
    void submit_rows(int n,const u8* const* w,const u16* const* x,u16* const* out=nullptr,int first=hidden){
        if(n<1 || n>maximum || !x || !w || serial>=waking-1)throw std::runtime_error("grouped job arguments");
        if(!reading)drain();
#ifdef FLASH_SPLIT_DOWN
        down_rows=hidden;
#endif
        destination=nullptr;
        mapped_rows=out!=nullptr;
        require(first==hidden || (weighted && PartialDown::valid(n,first)),
                "unexpected CPU down partition");
        part=first;
        for(int j=0;j<n;j++){
            if(out){
                require(out[j],"null host output");
                targets[j]=out[j];
            }
            if(!w[j] || !x[j])throw std::runtime_error("missing grouped weight or input");
            weights[j]=w[j];input[j]=x[j];
        }
        count=n;
#ifdef FLASH_PAIR_ROWS
        pair_inputs();
        share_rows=weighted && n>=2 && !packet_count;
        if(weighted && n>=2){
            int active=packet_count?packet_count:count;
            tracked=active;
            for(int i=0;i<tracked;i++)gates_done[i].value.store(0,std::memory_order_relaxed);
            for(auto& ticket:gate_ticket)ticket.value.store(0,std::memory_order_relaxed);
            for(auto& ticket:down_ticket)ticket.value.store(0,std::memory_order_relaxed);
        }
#endif
        if(reading){release();return;}
        published.store(++serial,std::memory_order_release);
        published.notify_all();
    }
    bool supports_partial()const{return weighted;}
    void gate_done(){for(int i=0;i<workers;i++)wait_for(ready[i],serial);}
    void drain(){
        if(reading && release_rows.value.load(std::memory_order_relaxed)!=serial){
            count=0;
            release();
        }
        if(serial)for(int i=0;i<workers;i++)wait_for(finished[i],serial);
        reading=0;
    }
    const u16* y(int i)const{return mapped_rows?targets[i]:destination?destination+i*hidden:output[i].v;}
    const u16* act(int i)const{return inner[i].v;}
};
}
