#pragma once
#include "prefill.h"

namespace ds {
// Kept across sublayers. The other workspaces have one contiguous
// matrix per operation, and are reused once the stream consumes them.
struct Frame{
    U h[4][5120];
    float pre[4],post[4],comb[16],meta[24],raw[1];
};
struct Prompt {
    int n,start,mode;
    int from=0;     // First position with window keys. Set to start by a replay.
    Frame* f;
    U *x,*partial,*peer,*scratch,*weights,*query,*low,*window,*temp;
    float *score;
    Selection *route;
    int *selected,*keep,*items;
    Index* idx;
};
void capture_prompt_mean(U*,Prompt,int,Stream);
void prompt_begin(Prompt,Stream);
void prompt_attention(Prompt,const Layer&,Stream);
void prompt_route(Prompt,const Layer&,Stream);
void vision_route(Prompt,const Layer&,Stream,const float*,const B*);
void prompt_shared(Prompt,const Layer&,const float*,Stream);
void prompt_expert(Prompt,const B*,int offset,int count,const float*,Stream);
void prompt_sum(Prompt,Stream);
void prompt_finish(Prompt,Stream);
void prompt_last(Prompt,State*,Stream);
void prompt_dense(Quant,const U*,U*,U*,int,Stream,U* scratch=nullptr);
}

