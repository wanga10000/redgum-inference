#pragma once
#include "spark.hpp"
#include <fcntl.h>

namespace flash {
// Take everything off both cards before the machine sleeps, and put it back
// at the same addresses afterwards. Experts are read from the checkpoint
// again. The rest goes through an unnamed file. Host memory does not change.
struct Parking {
    using Clock=std::chrono::steady_clock;
    Runner& run;
    Resident& source;
    spark::Engine& draft;
    bool parked=false;
    static constexpr size_t half=spark::routed_bytes/2;
    static constexpr size_t piece=8ull<<20;
    static constexpr int threads=20;
    struct Piece{Arena* arena;u8* p;size_t n;off_t at;};
    std::vector<Piece> pieces;
    int file=-1;
    off_t length=0;
    Parking(Runner& run,Resident& source,spark::Engine& draft):run(run),source(source),draft(draft){
        file=open("build/cache",O_TMPFILE|O_RDWR|O_DIRECT|O_CLOEXEC,0600);
        list();
        require(file>=0 && !posix_fallocate(file,0,length),"parking file in build/cache");
    }
    Parking(const Parking&)=delete;
    ~Parking(){if(file>=0)close(file);}
    void list(){
        pieces.clear();length=0;
        for(auto* a:Arena::all)for(auto& x:a->ranges)for(size_t i=0;x.keep && i<x.size;i+=piece){
            pieces.push_back({a,x.base+i,std::min(piece,x.size-i),length});
            length+=pieces.back().n;
        }
    }
    void move(const Piece& x,u8* buf,bool save){
        x.arena->select();
        if(save)HIP_OK(hipMemcpy(buf,x.p,x.n,hipMemcpyDeviceToHost));
        for(size_t i=0;i<x.n;){
            auto n=save?pwrite(file,buf+i,x.n-i,x.at+i):pread(file,buf+i,x.n-i,x.at+i);
            if(n<0 && errno==EINTR)continue;
            require(n>0 && !(n%4096),"parking file transfer");
            i+=n;
        }
        if(!save)HIP_OK(hipMemcpy(x.p,buf,x.n,hipMemcpyHostToDevice));
    }
    void park(){
        const auto begin=Clock::now();
        list();
        for(auto* a:Arena::all)a->sync();
        std::atomic<size_t> next{0};
        reference::parallel(threads,[&](int){
            std::unique_ptr<u8,decltype(&free)> buf((u8*)std::aligned_alloc(4096,piece),free);
            require(buf!=nullptr,"parking buffer");
            for(size_t k;(k=next++)<pieces.size();)move(pieces[k],buf.get(),true);
        },threads);
        for(auto* a:Arena::all)for(auto& x:a->ranges)a->detach(x);
        parked=true;
        const double s=std::chrono::duration<double>(Clock::now()-begin).count();
        printf("park GiB=%.2f seconds=%.2f rate=%.2f\n",length/double(GiB),s,length/double(GiB)/s);
    }
    void unpark(){
        const auto begin=Clock::now();
        source.guard.throttle();
        for(auto* a:Arena::all)for(auto& x:a->ranges)a->attach(x);
        std::vector<int> ids;
        for(int id=0;id<Resident::total;id++)if(source.loc[id]>=0)ids.push_back(id);
        // Every thread reads, packs and uploads on its own, main experts first.
        constexpr size_t stride=Resident::stride;
        const int hot=int(ids.size()),routed=hot+2*int((half+piece-1)/piece),jobs=routed+int(pieces.size());
        std::atomic<int> next{0};
        reference::parallel(threads,[&](int){
            Direct reader(run.model,1);
            std::vector<u8> packed(2*stride);
            for(int k;(k=next++)<jobs;){
                if(k<hot){
                    auto raw=reader.read(0,ids[k]/experts,ids[k]%experts);
                    for(int r=0;r<2;r++){
                        pack_rank(raw,r,packed.data()+r*stride);
                        upload_expert(run.c[r]->hot.get(),source.loc[ids[k]],packed.data()+r*stride);
                    }
                }else if(k>=routed)move(pieces[k-routed],reader.buf.get(),false);
                else{
                    static_assert(piece<=Direct::bytes);
                    const int r=(k-hot)%2;
                    const size_t at=size_t((k-hot)/2)*piece,n=std::min(piece,half-at);
                    draft.mirror->read(r,at,reader.buf.get(),n);
                    run.c[r]->select();
                    HIP_OK(hipMemcpy(draft.slots[r]+at,reader.buf.get(),n,hipMemcpyHostToDevice));
                }
            }
        },threads);
        source.guard.check();
        parked=false;
        const double s=std::chrono::duration<double>(Clock::now()-begin).count(),gib=(2.*(hot*stride+half)+length)/GiB;
        printf("unpark experts=%d GiB=%.2f seconds=%.2f rate=%.2f\n",hot,gib,s,gib/s);
    }
};
}
