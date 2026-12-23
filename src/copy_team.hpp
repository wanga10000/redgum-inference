#pragma once
#include "cpu_map.hpp"
#include <atomic>
#include <thread>
#include <immintrin.h>
#include "resident.hpp"

namespace flash {
// Parallelize one copy across the two memory nodes of this rank. These
// helpers sleep between uploads and do not run during single-token work.
class CopyTeam {
    static constexpr size_t bytes=Resident::stride;
    struct alignas(64) Signal{std::atomic<unsigned> value{0};};
    Signal request,done[8];
    std::thread pool[8];
    unsigned epoch=0;
    int rank,workers;
    u8* target=nullptr;
    const u8* from=nullptr;
    static void copy(u8* dst,const u8* src,size_t begin,size_t end){
        for(size_t i=begin;i<end;i+=256){
            if(i+2048<end)_mm_prefetch((const char*)src+i+2048,_MM_HINT_T0);
            for(int j=0;j<8;j++){
                auto v=_mm256_loadu_si256((const __m256i*)(src+i+32*j));
                _mm256_stream_si256((__m256i*)(dst+i+32*j),v);
            }
        }
        _mm_sfence();
    }
    void loop(int id){
        cpu_set_t cpu;CPU_ZERO(&cpu);
        CPU_SET(cpu_of(rank*24+id%2*12+id/2),&cpu);
        // A failed affinity request only affects performance.
        (void)pthread_setaffinity_np(pthread_self(),sizeof(cpu),&cpu);
        unsigned prev=0;
        while(true){
            request.value.wait(prev,std::memory_order_acquire);
            prev=request.value.load(std::memory_order_acquire);
            if(!target)return;
            static_assert(bytes%256==0);
            size_t low=256*((bytes/256)*id/workers);
            size_t high=256*((bytes/256)*(id+1)/workers);
            copy(target,from,low,high);
            done[id].value.store(prev,std::memory_order_release);
            done[id].value.notify_one();
        }
    }
    void publish(){
        request.value.store(++epoch,std::memory_order_release);
        request.value.notify_all();
    }
    void stop(){
        target=nullptr;publish();
        for(auto& t:pool)if(t.joinable())t.join();
    }
public:
    CopyTeam(int r,int n):rank(r),workers(n){
        require(n>=1 && n<=8,"copy team size");
        try{if(n>1)for(int i=0;i<n;i++)pool[i]=std::thread(&CopyTeam::loop,this,i);}
        catch(...){stop();throw;}
    }
    ~CopyTeam(){stop();}
    void run(u8* dst,const u8* src){
        if(workers==1){copy(dst,src,0,bytes);return;}
        target=dst;from=src;publish();
        for(int i=0;i<workers;i++)done[i].value.wait(epoch-1,std::memory_order_acquire);
    }
};
}
