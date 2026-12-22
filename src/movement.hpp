#pragma once
#include "wanga.hpp"
#include "resident.hpp"
#include "heat.hpp"
#include "assist_store.hpp"
#include <condition_variable>
#include <mutex>
namespace flash {
hipError_t mapped_upload(u8*,const u8*,int,hipStream_t,int);
// The current map remains immutable while transfers target unused slots.
// Host and device sources remain readable for the whole next forward pass.
// Publish both new halves together at a token boundary.
template<class Store> class PlacementTransfers {
    static constexpr size_t bytes=Resident::stride;
    static constexpr int depth=2;
    struct Slot{int cpu,gpu;};
    struct Job{Move ids;Slot source,target;const u8* local[2]{};};
    struct Lane{
        Arena queue;
        u8 *up,*down;
        GpuTeam* team;
        bool direct=false;
        Lane(Card& c):queue(c.card),team(c.hot.get()){
            up=queue.pinned<u8>(bytes);
            down=queue.pinned<u8>(bytes);
        }
        void submit(const Job& job,u8* host,int parts=1,int blocks=0,const u8* mapped=nullptr){
            auto* dst=host+bytes*job.target.cpu;
            auto* src=host+bytes*job.source.cpu;
            auto target=const_cast<u8*>(resident_slot(team,job.target.gpu));
            // The held copy and free target are disjoint from the
            // outgoing resident. Submit this short copy before DMA to
            // reduce interference with drafting on the compute stream.
            auto local=job.local[queue.card];
            if(local)HIP_OK(hipMemcpyAsync(target,local,bytes,hipMemcpyDeviceToDevice,queue.stream));
            auto origin=resident_slot(team,job.source.gpu);
            for(int j=0;j<parts;j++){
                size_t off=bytes*j/parts;
                queue.get((direct?dst:down)+off,origin+off,bytes*(j+1)/parts-off);
                // Bound the number of queued background copies. Leave
                // the final synchronization to drain before publication.
                if(parts>1 && (j+1)%3==0 && (j+1<parts || !local))queue.sync();
            }
            if(!local && blocks){
                require(direct && mapped && parts==6,"mapped transfer source");
                if constexpr(upload_grid>0)
                    HIP_OK(mapped_upload(target,mapped,bytes,queue.stream,blocks));
                else throw std::runtime_error("upload unavailable");
            }else if(!local){
                if(!direct)std::memcpy(up,src,bytes);
                for(int j=0;j<parts;j++){
                    size_t off=bytes*j/parts;
                    queue.put(target+off,(direct?src:up)+off,bytes*(j+1)/parts-off);
                    if(parts>1 && (j+1)%3==0 && j+1<parts)queue.sync();
                }
            }
        }
        void drain(const Job& job,u8* host){
            queue.sync();
            if(!direct)std::memcpy(host+bytes*job.target.cpu,down,bytes);
        }
    };
    std::vector<const u8*> mapped_src[2];
    Store& data;
    StepWatch& watch;
    int cap;
    std::vector<Slot> spare;
    std::vector<Job> jobs;
    std::vector<Move> plan;
    // Destruction order drains and destroys transfer streams before
    // removing the registrations. The existing pool outlives both.
    struct Registrations{
        struct Chunk{int rank;u8* ptr;};
        std::vector<Chunk> list;
        void clear(){
            while(!list.empty()){
                auto [r,p]=list.back();
                HIP_OK(hipSetDevice(r));
                HIP_OK(hipHostUnregister(p));
                list.pop_back();
            }
        }
        ~Registrations(){
            for(auto [r,p]:list){
                (void)hipSetDevice(r);
                (void)hipHostUnregister(p);
            }
        }
    } registered;
    std::unique_ptr<Lane> lane[2][depth];
    std::mutex lock;
    std::condition_variable wake;
    int remaining=0,count=0;
    bool fragment=false;
    // Each lane is drained in submission order. Publish a prefix only
    // after the DMA stream for that job has synchronized.
    struct alignas(64) Ready {std::atomic<int> count{0};};
    Ready finished[2];
    long epoch=0;
    bool stopping=false;
    std::exception_ptr error;
    std::thread workers[2];
    void loop(int r){
        long prev=0;
        try{
            cpu_set_t cpus;CPU_ZERO(&cpus);
            CPU_SET(24*r+11,&cpus);CPU_SET(24*r+23,&cpus);
            pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus);
            lane[r][0]->queue.select();
            for(;;){
                std::unique_lock guard(lock);
                watch.transfer[r].set("idle");
                wake.wait(guard,[&]{return stopping || epoch!=prev;});
                if(stopping)return;
                prev=epoch;
                guard.unlock();
                u8* host=data.pool[r].base;
                // The coordinator sets this at enqueue. All queues are
                // drained before it can start the next batch of moves.
                const int depth=fragment?1:2;
                for(int i=0;i<count+depth;i++){
                    auto& x=*lane[r][i%depth];
                    if(i>=depth){
                        watch.transfer[r].set("drain");x.drain(jobs[i-depth],host);
                        finished[r].count.store(i-depth+1,std::memory_order_release);
                    }
                    if(i<count){
                        if constexpr(requires{data.pace_us;})
                            if(i>=depth && data.pace_us)std::this_thread::sleep_for(std::chrono::microseconds(data.pace_us));
                        watch.transfer[r].set("issue");
                        // Bound PCIe reads during greedy verification.
                        // Keep the ordinary path on other requests.
                        const int blocks=fragment && x.direct?upload_grid:0;
                        x.submit(jobs[i],host,fragment?6:1,blocks,
                            blocks?mapped_src[r].at(jobs[i].source.cpu):nullptr);
                    }
                }
                guard.lock();remaining--;
                wake.notify_all();
            }
        }catch(...){
            std::lock_guard guard(lock);
            error=std::current_exception();wake.notify_all();
        }
    }
    void stop(){
        {std::lock_guard guard(lock);stopping=true;wake.notify_all();}
        for(auto& t:workers)if(t.joinable())t.join();
    }
public:
#ifdef FLASH_MAPPED_UPLOAD
    static constexpr int upload_grid=3;
#else
    static constexpr int upload_grid=0;
#endif
    AssistStore* cache=nullptr;
    int capacity()const{return cap;}
    long moved=0;
    double waited=0;
    int pending=0;
    PlacementTransfers(Runner& run,Store& d,int limit):data(d),watch(run.watch),cap(limit),spare(limit),jobs(limit),plan(limit){
        require(cap>0 && cap<=32 && d.pool[0].length>=bytes*(Store::total-d.capacity+cap),"movement capacity");
        for(int i=0;i<cap;i++)spare[i]={Store::total-d.capacity+i,d.capacity+i};
        for(int r=0;r<2;r++){
            resident_slot(run.c[r]->hot.get(),d.capacity+limit-1);
            for(auto& ptr:lane[r])ptr=std::make_unique<Lane>(*run.c[r]);
        }
        try{for(int r=0;r<2;r++)workers[r]=std::thread(&PlacementTransfers::loop,this,r);}
        catch(...){stop();throw;}
    }
    ~PlacementTransfers(){stop();}
    void commit(){
        if(!pending)return;
        auto start=Resident::Clock::now();
        std::unique_lock guard(lock);
        wake.wait(guard,[&]{return !remaining || error;});
        if(error)std::rethrow_exception(error);
        waited+=std::chrono::duration<double>(Resident::Clock::now()-start).count();
        for(int i=0;i<count;i++){
            const auto& j=jobs[i];
            data.loc[j.ids.in]=j.target.gpu;
            data.loc[j.ids.out]=~j.target.cpu;
            spare[i]=j.source;
        }
        moved+=count;pending=0;
        if(cache)cache->release();
    }
    // Single producer only. Transfers publish completion under lock
    // after both rank streams have drained. Never wait for a pending
    // copy here. A late transfer uses the normal end-of-step commit.
    bool commit_ready(){
        if(!pending)return false;
        {
            std::unique_lock guard(lock,std::try_to_lock);
            if(!guard.owns_lock())return false;
            if(error)std::rethrow_exception(error);
            if(remaining)return false;
        }
        // Only the producer can enqueue, so a drained job stays drained.
        commit();
        return true;
    }
    // Only the producer calls these accessors. No next job can be
    // enqueued while the producer uses the previous placement.
    int available()const{
        if(!pending)return 0;
        return std::min(finished[0].count.load(std::memory_order_acquire),
                        finished[1].count.load(std::memory_order_acquire));
    }
    int extra_slot(int id,int n)const{
        for(int j=0;j<n;j++)if(jobs[j].ids.in==id)return jobs[j].target.gpu;
        return -1;
    }
    void unregister_pools(){
        if(registered.list.empty())return;
        use_direct(false);
        auto start=Resident::Clock::now();
        printf("unregistering chunks=%zu\n",registered.list.size());
        registered.clear();
        printf("registration released seconds=%.3f\n",std::chrono::duration<double>(Resident::Clock::now()-start).count());
    }
    bool register_pools(){
        commit();
        require(registered.list.empty(),"pool already registered");
        // Bound one registered address range without splitting any
        // per-rank expert. Optional smaller ranges limit how much has
        // to be revalidated together after a mapping invalidation.
        static_assert((512*bytes)%(2*1024*1024)==0 && bytes%4096==0);
        size_t units=512;
        if(auto value=std::getenv("DS_REGISTER_UNITS")){
            units=std::stoul(value);
            require(units>=1 && units<=512 && !(units&(units-1)),"registration units");
        }
        const size_t block=units*bytes;
        size_t reserve=16*GiB;
        if(auto value=wanga::func(1)?std::getenv("REDGUM_REG_MARGIN_GIB"):nullptr){
            double margin=std::stod(value);
            require(margin>=1 && margin<=64,"registration margin");
            reserve=size_t(margin*GiB);
        }
        printf("registration units=%zu block_bytes=%zu\n",units,block);
        auto begin=Resident::Clock::now();
        auto& list=registered.list;
        list.reserve(2*((data.pool[0].length+block-1)/block));
        for(int r=0;r<2;r++){
            auto& p=data.pool[r];
            HIP_OK(hipSetDevice(r));
            for(size_t offset=0;offset<p.length;offset+=block){
                data.guard.check();
                size_t n=std::min(block,p.length-offset);
                if(Guard::kb("MemAvailable:")*1024<reserve){
                    printf("registration fallback memory chunks=%zu\n",list.size());
                    registered.clear();return false;
                }
                auto status=hipHostRegister(p.base+offset,n,hipHostRegisterDefault);
                if(status!=hipSuccess){
                    printf("registration fallback chunks=%zu reason=%s\n",list.size(),hipGetErrorString(status));
                    (void)hipGetLastError();
                    registered.clear();return false;
                }
                list.push_back({r,p.base+offset});
                if constexpr(upload_grid==0)continue;
                void* mapped=nullptr;
                HIP_OK(hipHostGetDevicePointer(&mapped,p.base+offset,0));
                require(mapped && !(n%bytes) && !(uintptr_t(mapped)&15),"registration span");
                for(size_t k=0;k<n;k+=bytes)mapped_src[r].push_back(static_cast<const u8*>(mapped)+k);
            }
            printf("registration rank=%d bytes=%zu free=%.2f GiB\n",r,p.length,Guard::kb("MemAvailable:")*1024./GiB);
        }
        data.guard.check();
        printf("registration PASS chunks=%zu seconds=%.3f\n",list.size(),std::chrono::duration<double>(Resident::Clock::now()-begin).count());
        return true;
    }
    void use_direct(bool enable){
        commit();
        require(!enable || !registered.list.empty(),"direct transfers need registration");
        std::lock_guard guard(lock);
        require(!remaining,"active transfer");
        for(auto& group:lane)for(auto& item:group)item->direct=enable;
    }
    // Compare both directions at the beginning, middle and end of
    // the host pools. Only unused spare slots may be overwritten.
    void check_direct(){
        use_direct(true);
        int checked=0;
        for(int r=0;r<2;r++){
            u8* host=data.pool[r].base;
            auto& x=*lane[r][0];
            x.queue.select();
            for(int start:{0,Store::total/2,Store::total-1}){
                int a=start,b=start;
                while(data.loc[a]>=0)a=(a+1)%Store::total;
                while(data.loc[b]<0)b=(b+1)%Store::total;
                Job j{{a,b},{~data.loc[a],data.loc[b]},spare[0]};
                // Use the production grid on the spare slots and
                // compare both directions with the original bytes.
                { constexpr int grid=upload_grid;
                std::memset(host+j.target.cpu*bytes,grid+4,bytes);
                HIP_OK(hipMemset(const_cast<u8*>(resident_slot(x.team,j.target.gpu)),grid+8,bytes));
                x.submit(j,host,6,grid,grid?mapped_src[r].at(j.source.cpu):nullptr);x.drain(j,host);
                x.queue.get(x.down,resident_slot(x.team,j.source.gpu),bytes);
                x.queue.get(x.up,resident_slot(x.team,j.target.gpu),bytes);
                x.queue.sync();
                require(!memcmp(x.down,host+j.target.cpu*bytes,bytes),"direct download");
                require(!memcmp(x.up,host+j.source.cpu*bytes,bytes),"direct upload");
                checked+=2;
                }
            }
        }
        use_direct(false);
        printf("direct roundtrip PASS bytes=%zu\n",bytes*checked);
    }
    void advance(auto& heat){
        commit();
        enqueue(heat.select(data.loc,plan.data()));
    }
    // Restore the same logical set for a controlled A/B comparison.
    // Physical addresses can differ. Both halves follow the normal DMA path.
    void restore_set(const std::array<int,Store::total>& desired){
        commit();
        std::vector<int> in,out;
        for(int i=0;i<Store::total;i++){
            if(data.loc[i]<0 && desired[i]>=0)in.push_back(i);
            if(data.loc[i]>=0 && desired[i]<0)out.push_back(i);
        }
        require(in.size()==out.size(),"placement cardinality");
        for(size_t i=0;i<in.size();i+=cap){
            int n=std::min(size_t(cap),in.size()-i);
            for(int j=0;j<n;j++)plan[j]={in[i+j],out[i+j]};
            enqueue(n);commit();
        }
        std::vector<bool> device(data.capacity+cap),host(Store::total-data.capacity+cap);
        for(int i=0;i<Store::total;i++){
            int x=data.loc[i];
            require((x<0)==(desired[i]<0),"placement restore");
            auto& used=x<0?host:device;
            int slot=x<0?~x:x;
            require(!used.at(slot),"aliased slot");used[slot]=true;
        }
        for(auto s:spare){
            require(!device.at(s.gpu) && !host.at(s.cpu),"spare slot");
            device[s.gpu]=true;host[s.cpu]=true;
        }
    }
private:
    void enqueue(int n){
        require(n>=0 && n<=cap && !pending,"movement plan overflow");
        pending=n;
        if(!pending)return;
        std::lock_guard guard(lock);
        if(error)std::rethrow_exception(error);
        count=pending;
        fragment=cache!=nullptr;
        for(int i=0;i<count;i++){
            auto x=plan[i];
            Slot src{~data.loc[x.in],data.loc[x.out]};
            require(src.cpu>=0 && src.gpu>=0,"invalid swap direction");
            jobs[i]={x,src,spare[i]};
            if(cache){
                int slot=cache->promote(x.in);
                if(slot>=0)for(int r=0;r<2;r++)jobs[i].local[r]=cache->address(r,slot);
            }
        }
        for(auto& rank:finished)rank.count.store(0,std::memory_order_relaxed);
        remaining=2;epoch++;wake.notify_all();
    }
};
using Movement=PlacementTransfers<Resident>;
struct Dynamic:Resident {
    // Benchmark-only routing observations, no prompts or token IDs.
    // 0 advances the planner. A leading 1 means 40 top-six sets,
    // each followed by the observed number of hits. Larger sizes
    // through 32768 identify per-layer grouped prompt histograms.
    std::vector<u16> record;
    void note(u16 marker){if(record.capacity())record.push_back(marker);}
    Heat heat;
    std::unique_ptr<Movement> transfers;
    bool active=false,layer_moves=false;
    long hits=0,evaluated=0;
    int available()const{return layer_moves ? transfers->available():0;}
    Plan plan_for(Runner& run,int l,const ds::Selection& route,int ready)const{
        if(!ready)return Resident::prepare(run,l,route);
        require(layer_moves && ready>0 && ready<=transfers->pending,"invalid upload prefix");
        Plan p;
        for(int i=0;i<chosen;i++){
            int id=experts*l+route.id[i],slot=loc[id];
            if(slot>=0){p.gpu(i,slot);continue;}
            int incoming=transfers->extra_slot(id,ready);
            if(incoming>=0)p.gpu(i,incoming);
            else p.host(i,pool[0].base+stride*(~slot),pool[1].base+stride*(~slot));
        }
        return p;
    }
    Dynamic(const char* path,int capacity,Policy config):Resident(path,capacity,config.limit),heat(config){}
    Plan prepare(Runner& run,int l,const ds::Selection& route,int snapshot=-1){
        if(active)heat.observe_token(l,route.id);
        int ready=snapshot<0?available():snapshot;
        auto p=plan_for(run,l,route,ready);
        if(active && record.capacity()){
            if(l==0)record.push_back(1);
            for(int i=0;i<chosen;i++)record.push_back(route.id[i]);
            // Low byte records actual hits. Upper byte is the completed
            // upload prefix used for this layer on both ranks.
            record.push_back(p.local|(ready<<8));
        }
        // Optional benchmark trace of committed target routes, no token IDs.
        static FILE* path=[]{
            auto name=std::getenv("REDGUM_COMMITTED_ROUTES");
            FILE* f=name?std::fopen(name,"wbx"):nullptr;
            require(!name || f,"opening routing trace");
            return f;
        }();
        if(path){
            u16 row[8]={u16(l),u16(p.local)};
            std::copy_n(route.id,chosen,row+2);
            require(std::fwrite(row,sizeof(row),1,path)==1,"writing routing trace");
            if(l==layers-1)std::fflush(path);
        }
        hits+=p.local;evaluated+=chosen;
        return p;
    }
    Plan rank_prepare(Runner& run,int l,const ds::Selection& route,int r){
        if(!r)return prepare(run,l,route);
        return Resident::prepare(run,l,route);
    }
    void after(){if(active){note(0);transfers->advance(heat);}}
};
}

