#pragma once
#include "context_size.h"
#include <stdint.h>
#include <hip/hip_runtime_api.h>

namespace ds {
using U=uint16_t;
using B=uint8_t;
using Stream=hipStream_t;
// Distinct format tags. Legacy tags 5, 6, 8 describe integer codes.
inline constexpr int mx8=9,bf16_matrix=16,bf16_head=17;
struct Quant {
    int width,rows,bits;
    const B *q,*sc,*mn;
    const U *base,*bias;
    bool striped=false;
};
void stripe(Quant&,Stream,bool);
void verify_stripe(Quant,Stream,B*,U*,U*,int*);
struct Link {
    const float *fn,*sc,*bias,*norm;
};
struct Index {
    U key[128],q[4096],weight[32];
    float scores[flash256::capacity],blocks[flash256::capacity/8];
    int keep[flash256::mask_words],selected[512];
};
void select_index(Index*,int,int,Stream);
struct Layer {
    Index* idx;
    U* keys;
    const U *ik,*iq,*iweights;
    const float* inorm;
    int index,shared_width;
    Link attn,ffn;
    Quant qa,qb,kv,oa[4],ob,gu,down,ngram;
    const float *qr_norm,*kv_norm,*sink,*gate,*router,*correction,*compress_norm;
    const U* router_bf;
    int router_mode;
    const U* compressor;
    U *ring,*compressed;
    float *pair;
};
struct Selection{int id[6];float weights[6];};
struct Post{
    U x[5120];
    Selection route;
};
struct State{
    U h[4][5120];
    float pre[4],post[4],comb[16],meta[24];
    U x[5120],a[5120],ffn[5120],qr[1280],qb[16384],key[512],oa[4096];
    U ngram[6144],kvtable[25600];
    float raw[1024],score[384];
    U latent[512];
    U gated[2560],inner[1280],shared[5120];
    U all[6][5120],gpu[6][5120];
    Post work;
    float logits[64640];
    U attn_rows[640][512];
};
void begin(State*, Stream);
void capture_mean(U*,const State*,int,int,int,Stream);
void publish_mean(U*,const U*,int,int,Stream);
void decode_attention(State*,const Layer&,int,Stream,int);
void attention_cache(State*,const Layer&,int,Stream,int,hipEvent_t=nullptr,int=0);
void attention_values(State*,const Layer&,int,Stream,int,int,hipEvent_t=nullptr,int=0);
void pre_attention(State*,const Layer&,int position,Stream,int mode=0,int opt=0,hipEvent_t=nullptr,int=0);
void select_experts(State*,const Layer&,const U* peer,Stream,Post* mapped=nullptr,int opt=0);
void route_kernel(const U*,float*,Selection*,int,const float*,const float*,Post*,int,Stream,const U* compact=nullptr,int kind=0);
void shared_expert(State*,const Layer&,const float* silu,Stream,int opt=0);
void finish_experts(State*,const U* peer,Stream,bool main=true);
void set_refusal(const float*,float);
bool refusal_enabled();
void combine(State*,int mapping,Stream,const U* mapped=nullptr);
void head(State*,const float*,Quant,Stream);
void linear(Quant,const U*,U*,Stream);
void linear_f32(Quant,const U*,float*,Stream);
void test_linear(Quant,const U*,U*,Stream,int);
}

