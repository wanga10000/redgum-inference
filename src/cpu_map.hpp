#pragma once
// WANGA_FUNC_9. The thread layout is written for an EPYC 7642 with four NUMA
// nodes of 12 cores and three cores per L3, so reference CPU v is core v%12 of
// node v/12. On a Threadripper PRO 3995WX in NPS1 mode, CPUs 0-63 are physical
// cores and every four share an L3. Each reference group of three cores takes
// the first three cores of one L3, and each node takes four L3 groups.
#include "wanga.hpp"
namespace flash {
inline int cpu_of(int v){
    if(!wanga::func(9))return v;
    const int node=v/12,index=v%12;
    return node*16+(index/3)*4+index%3;
}
}
