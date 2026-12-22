#pragma once
#include "trunk.h"

namespace spark_gpu {
using ds::U;
using ds::B;
using ds::Stream;
using ds::State;
struct Stage {
    ds::Link attn,ffn;
    const U *qa,*qb,*kv,*oa,*ob,*gu,*down;
    const float *qr_norm,*kv_norm,*sink,*router,*bias;
    const B *weights;
    U *cache;
};
struct Device {
    State* a;
    Stage l[3];
    const U *main,*prev,*next;
    const float *norm,*outnorm,*table;
    U *context,*keys,*query;
    float *scores;
    int *path;
    float* margin;
};
void projection(int mode);
bool packed_projection();
void seed(Device,const U*,int,int,Stream);
void attention(Device,int,int,Stream);
void start_group(State*,Stream);
void experts(Device,int,const State*,Stream,bool grouped=false);
void walk(Device,const State*,int,Stream);
// Two contexts, five rows each, in one array of ten states. The head and
// the walk use the first three rows of each.
constexpr int pair_rows=3;
void attention_pair(Device,int,const int* anchors,U* const* caches,Stream);
void experts_pair(Device,int,const State*,Stream,int rows);
void compact_pair(State*,Stream);
void walk_pair(Device,const State*,const int* anchors,Stream,float);
void test_walk(Device,const State*,int,Stream,int,float);
}
