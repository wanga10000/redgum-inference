#pragma once
#include "trunk.h"
#include "device.h"
#include <stdexcept>
namespace verify {
using Peak=unsigned long long;
constexpr int half_vocab=64640;
constexpr int peak_parts=32;
void local_peaks(const ds::State*,int,Peak*,ds::Stream);
inline int winner(const Peak* left,const Peak* right,int parts){
    Peak a=0,b=0;
    for(int j=0;j<parts;j++){
        if(left[j]>a)a=left[j];
        if(right[j]>b)b=right[j];
    }
    bool second=(b>>32)>(a>>32);
    Peak v=second?b:a;
    if((v>>32)==0xffffffffu)throw std::runtime_error("nonfinite logit");
    unsigned id=~unsigned(v);
    if(id>=half_vocab)throw std::runtime_error("invalid local winner");
    return int(id)+(second?half_vocab:0);
}

struct Group {
    ds::State* state;
    const uint8_t* weights[36];
    int loc[36];
    int count;
};
struct Masks {int row[6];};
struct Partial {
    int first=5120,rows=0;
    int location[3]{},slot[3]{};
};
void finish_partial(ds::State*,Partial,const uint8_t*,const ds::U*,ds::Stream);
void gather_partial(ds::State*,int,Masks,const ds::U*,int,ds::Stream);
// main=false leaves the DSpark draft model unchanged.
void join(ds::State*,const ds::State*,int,ds::Stream,bool main=true);
void estimate_experts(const ds::State*,ds::State*,int,const ds::Layer&,float*,ds::Stream);
// Set once before concurrent dispatch or at an idle diagnostic boundary.
void specialize(bool);
void specialize_links(bool);
void trial_router(ds::State*,const ds::U*,int,int,ds::Stream);
void route(ds::State*,const ds::State*,int,const ds::Layer&,ds::Post*,int,ds::Stream);
void gather(ds::State*,int,Masks,const ds::U*,ds::Stream);
void gram_load(ds::State*,const ds::U*,int,ds::Stream);
void gram_half(ds::State*,int,ds::Quant,int,ds::Stream);
void gram_fetch(ds::State*,const ds::State*,int,int,ds::Stream);
void first(ds::State*,int,const ds::Layer&,ds::Stream,bool ready=false);
void shared(ds::State*,int,const ds::Layer&,const float*,ds::Stream);
void parallel_outputs(ds::State*,int,const ds::Layer&,ds::Stream);
void parallel_head(ds::State*,int,const float*,const ds::Quant&,ds::Stream);
// If down_ready is supplied only the input matrices need to be ready
// when this call starts. The stream waits before the first down read.
void repeated(const Group&,const float*,int,ds::Stream,hipEvent_t down_ready=nullptr);
void issue(Group,const float*,ds::Stream);
void outputs(ds::State*,const ds::Layer&,int,ds::Stream);
void head(ds::State*,const float*,ds::Quant,int,ds::Stream);

// Only the 128-row rings can overwrite still-valid history. Compressed
// entries and their index keys are append-only and position bounded.
// The three ratio-two compressors get private scratch for new half pairs.
constexpr int width=6;
struct Undo {
    ds::U ring[40][width][512];
    float pair[3][1+width/2][1024];
};
struct Ends {
    ds::U* rings[40];
    float* pairs[3];
};
struct Segment {
    int start,size,offset;
    ds::U *ring,*extra,*keys;
    float* pair;
};
void cache_packed(ds::State*,ds::Index*,Undo*,const Segment*,int,const ds::Layer&,ds::Stream);
void cache(ds::State*,ds::Index*,Undo*,int,int,const ds::Layer&,ds::Stream,int offset=0);
// The same state and index slots must visit every layer in order in one stream.
void cache_sequence(ds::State*,ds::Index*,Undo*,int,int,const ds::Layer&,ds::Stream,
                    int offset=0,bool joint=false);
void save(Undo*,Ends,int,int,ds::Stream);
void commit(Undo*,Ends,int,int,int,ds::Stream);
}
