#pragma once
#include "cpu_map.hpp"
#include "expert.hpp"
#include <thread>
#include <pthread.h>
#include <sched.h>
#include <atomic>
namespace flash {
// First-touch each half of all three matrices from the cores assigned
// to its rows. One 4KiB page straddles the midpoint of each matrix.
inline void touch_halves(u8* p,size_t bytes,int rank,bool reverse=false){
    constexpr size_t page=4096;
    static_assert(matrix_bytes%page==0);
    require(bytes%matrix_bytes==0,"weight buffer span");
    std::atomic<bool> failed=false;
    auto fill=[&](int half){
        cpu_set_t cpus;CPU_ZERO(&cpus);
        CPU_SET(cpu_of(rank*24+(half^int(reverse))*12),&cpus);
        if(pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus)){
            failed=true;return;
        }
        for(size_t off=0;off<bytes;off+=matrix_bytes){
            size_t split=matrix_bytes/(2*page)+(off/matrix_bytes%2);
            size_t first=half?split:0,last=half?matrix_bytes/page:split;
            for(size_t k=first;k<last;k++)p[off+k*page]=0;
        }
    };
    std::jthread a(fill,0),b(fill,1);
    a.join();b.join();
    require(!failed,"weight affinity");
}
}
