#pragma once
#include <stdint.h>
struct GpuTeam;
struct Batch {
    const uint8_t* slots[6];
    int count;
};
extern "C" {
GpuTeam* create_team(int device,int capacity,float* lut,uint8_t* weights);
void upload_expert(GpuTeam*,int slot,const uint8_t* weights);
void submit_experts(GpuTeam*,const int* slots,int n,const uint16_t* input,int variant);
void collect_experts(GpuTeam*,uint16_t* act,uint16_t* output);
void free_team(GpuTeam*);
float bench_experts(GpuTeam*,int n,int variant,int iters);
}
extern "C" const float* device_lut(GpuTeam*);
extern "C" void hot_experts(GpuTeam*,const int*,int,const uint16_t*,uint16_t*,void*);
extern "C" const uint8_t* resident_slot(GpuTeam*,int);
