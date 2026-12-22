#pragma once
#include "runner.hpp"
#include "direct.hpp"
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <fstream>
#include <filesystem>
#include <sstream>

namespace flash {
constexpr size_t GiB=1ull<<30;
struct Guard {
    std::string sensor;
    unsigned long long swap;
    // SwapFree is global. A different workload growing its swap cannot
    // indicate worker paging when cgroup v2 explicitly forbids it here.
    static bool no_service_swap(){
        std::ifstream group("/proc/self/cgroup");
        std::string line;
        while(std::getline(group,line)){
            if(!line.starts_with("0::/") || line.find("..")!=std::string::npos)continue;
            const auto dir="/sys/fs/cgroup"+line.substr(3);
            std::ifstream limit(dir+"/memory.swap.max"),used(dir+"/memory.swap.current");
            std::string a,b;
            return (limit>>a) && (used>>b) && a=="0" && b=="0";
        }
        return false;
    }
    static u64 kb(const char* which){
        std::ifstream file("/proc/meminfo");
        std::string key,line;
        u64 value;
        while(std::getline(file,line)){
            std::istringstream row(line);
            if(row>>key>>value && key==which)return value;
        }
        throw std::runtime_error("missing memory stats");
    }
    int temp()const{
        int t=0;std::ifstream s(sensor);
        require(bool(s>>t)&&t>0 && t<110000,"NVMe temperature");
        return t;
    }
    Guard():swap(kb("SwapFree:")){
        for(auto& entry:std::filesystem::directory_iterator("/sys/class/nvme/nvme0"))
            if(entry.path().filename().string().starts_with("hwmon"))sensor=entry.path().string()+"/temp1_input";
        temp();
    }
    void check(size_t remain=0)const{
        require(access("build/stop",F_OK)!=0,"stop file");
        require(kb("MemAvailable:")*1024>12*GiB+remain,"host memory margin");
        if(kb("SwapFree:")+131072<swap)
            require(no_service_swap(),"swap growth");
    }
    // A SMART query can take 9 ms when it wakes an idle SSD, and a prompt
    // chunk asks once per layer. The sensor does not move that fast.
    void throttle_timed(){
        auto now=std::chrono::steady_clock::now();
        if(now<next_sample)return;
        throttle();
        next_sample=now+std::chrono::seconds(2);
    }
    std::chrono::steady_clock::time_point next_sample{};
    void throttle()const{
        int sample=temp();
        if(sample>=73000){
            fprintf(stderr,"NVMe pause at %.1f C\n",sample*.001);
            // Repeated SMART requests can keep an idle SSD awake.
            // Keep checking host limits and stop requests every 2 s.
            // Never restart reads without a fresh temperature sample.
            do{
                for(int i=0;i<60;i++){sleep(2);check();}
                sample=temp();
            }while(sample>65500);
            fprintf(stderr,"NVMe resumed at %.1f C\n",sample*.001);
        }
    }
};
struct Pool {
    u8* base=nullptr;
    size_t length=0;
    Pool()=default;
    Pool(const Pool&)=delete;
    ~Pool(){if(base)munmap(base,length);}
    void allocate(int rank,size_t n,bool small=false){
        length=n;
        auto p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        require(p!=MAP_FAILED,"expert pool mmap");base=(u8*)p;
        unsigned long nodes=3ul<<(2*rank);
        require(!syscall(SYS_mbind,p,n,MPOL_INTERLEAVE,&nodes,5ul,0ul),"expert pool mbind");
        require(!madvise(p,n,small?MADV_NOHUGEPAGE:MADV_HUGEPAGE),"expert page advice");
    }
};
struct Resident {
    static constexpr int total=layers*experts;
    static constexpr size_t stride=mx::Active::unit;
    Guard guard;
    Pool pool[2];
    std::array<int,total> loc;
    int capacity;
    using Clock=std::chrono::steady_clock;
    Resident(const char* profile,int count,int spare=0):capacity(count){
        require(capacity>0 && capacity<total,"placement capacity");
        loc.fill(INT_MIN);
        std::ifstream f(profile);
        for(int i=0;i<total;i++){
            int id;
            require(bool(f>>id)&&id>=0 && id<total && loc[id]==INT_MIN,"placement order");
            loc[id]=i<capacity?i:-1;
        }
        int cold=0;
        for(auto& x:loc)if(x<0)x=~cold++;
        guard.check(2*stride*(cold+spare));
        bool small=std::getenv("DS_PAGES4K");
        for(int r=0;r<2;r++)pool[r].allocate(r,stride*(cold+spare),small);
        printf("expert pages=%s\n",small?"4K":"THP");
        printf("pools %.2f GiB RAM, %d GPU experts, %d host experts\n",2.*stride*(cold+spare)/GiB,capacity,cold);
    }
    void load(Runner& run){
        auto begin=Clock::now();
        constexpr int batch=8;
        static_assert(total%batch==0);
        std::vector<u8> staging[2];
        for(auto& p:staging)p.resize(batch*stride);
        // The dense weights have been copied. Discard clean cached pages
        // of this read-only checkpoint before allocating physical RAM.
        run.model.release_cache();
        printf("after checkpoint cache advice free %.2f available %.2f GiB\n",
            guard.kb("MemFree:")*1024./GiB,guard.kb("MemAvailable:")*1024./GiB);
        Direct reader(run.model,batch);
        int peak=0;
        for(int start=0;start<total;start+=batch){
            if(start%64==0){
                guard.check();
                peak=std::max(peak,guard.temp());
                guard.throttle();
            }
            reference::parallel(batch,[&](int i){
                int id=start+i,slot=loc[id];
                auto raw=reader.read(i,id/experts,id%experts);
                for(int r=0;r<2;r++){
                    auto dst=slot<0?pool[r].base+stride*(~slot):staging[r].data()+stride*i;
                    pack_rank(raw,r,dst);
                }
            });
            for(int i=0;i<batch;i++){
                int slot=loc[start+i];
                if(slot>=0)for(int r=0;r<2;r++)upload_expert(run.c[r]->hot.get(),slot,staging[r].data()+stride*i);
            }
            if((start+batch)%experts==0){
                int done=start+batch;
                double elapsed=std::chrono::duration<double>(Clock::now()-begin).count();
                printf("load %d/40 %.2f s %.2f GiB/s free %.2f GiB NVMe %.2f peak %.2f C\n",
                    done/experts,elapsed,2.*stride*done/GiB/elapsed,guard.kb("MemAvailable:")*1024./GiB,
                    guard.temp()*.001,peak*.001);
            }
        }
        guard.check();
    }
    Plan prepare(Runner&,int l,const ds::Selection& route)const{
        Plan p;
        for(int i=0;i<chosen;i++){
            int slot=loc[experts*l+route.id[i]];
            if(slot>=0)p.gpu(i,slot);
            else p.host(i,pool[0].base+stride*(~slot),pool[1].base+stride*(~slot));
        }
        return p;
    }
};
}

