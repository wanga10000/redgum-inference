#pragma once
#include "model.hpp"
#include "heat.hpp"
#include "context_size.h"
#include "mx_layout.h"
#include <algorithm>
namespace flash {
// Prompt-only device buffers hold independent immutable copies during
// generation. Logical IDs survive CPU pool swaps. Rank threads only read
// a published plan. The coordinator alone manages lifetime and LRU state.
class AssistStore {
    static constexpr int max_slots=227;
    static constexpr int reserved=32768;
    int ordinary[2]{},active=0;
    const Heat* heat=nullptr;
    float retention(int j)const{
        if(owner[j]<0)return -1e9f;
        return 8.f*heat->score(owner[j])-float(clock-stamp[j]);
    }
    static constexpr size_t bytes=mx::Active::unit;
    int owner[max_slots],where[layers*experts],limit[2]{};
    int stamp[max_slots]{},clock=0;
    bool busy[max_slots]{};
    int from[max_slots]{},to[max_slots]{};  // positions of a history slot
    bool held[max_slots]{};
    u8* dev[2][max_slots]{};
public:
    long hits=0,saved=0,uploads=0,overflow=0;
    int size()const{return active?active:limit[0];}
    static bool fits(int prompt,int generated,bool protected_history){
        // Leave a full verifier group of padding above the request.
        return !protected_history && prompt>0 && generated>0 &&
               prompt<=reserved-6 && generated<=reserved-6-prompt;
    }
    // Call once after the fixed prompt buffers have been added. The
    // four histories live in layers 2, 8, 14 and 20. Other layers alias
    // these allocations and must never be added a second time.
    template<class Layers>void extend(int r,Layers& layer,int positions){
        static_assert(flash256::capacity==262144);
        require(!ordinary[r] && limit[r]>0,"duplicate loan");
        ordinary[r]=limit[r];
        for(int l:{2,8,14,20}){
            int ratio=l==20?1:2;
            auto span=[&](u16* base,int columns){
                require(base,"history allocation");
                const int first=limit[r];
                add(r,base+(reserved/ratio)*columns,
                    size_t((positions-reserved)/ratio)*columns*sizeof(u16));
                const size_t row=columns*sizeof(u16);
                for(int i=first;i<limit[r];i++){
                    const size_t at=(i-first)*bytes;
                    from[i]=reserved+int(at/row)*ratio;
                    to[i]=reserved+int((at+bytes+row-1)/row)*ratio;
                }
            };
            span(layer[l].keys,128);
            span(layer[l].compressed,512);
        }
        require(limit[r]-ordinary[r]==(positions==flash256::capacity?76:167),"unexpected history capacity");
    }
    void add(int r,void* ptr,size_t length){
        require(r>=0 && r<2 && ptr,"assist span");
        auto b=static_cast<u8*>(ptr);
        for(size_t k=0;k+bytes<=length;k+=bytes){
            require(limit[r]<max_slots,"too many assist slots");
            dev[r][limit[r]++]=b+k;
        }
    }
    void reset(const Heat* scores=nullptr){
        require(limit[0]>0 && limit[0]==limit[1] && ordinary[0]==ordinary[1],"assist spans");
        heat=ordinary[0]?scores:nullptr;
        active=ordinary[0] && !heat?ordinary[0]:limit[0];
        std::fill_n(owner,max_slots,-1);
        std::fill_n(where,layers*experts,-1);
        std::fill_n(stamp,max_slots,0);
        std::fill_n(held,max_slots,false);
        release();
        clock=0;hits=saved=uploads=overflow=0;
    }
    // Reuse only on a new short operation with the same full loan.
    // Reset per-operation counters and rebase ages before the first
    // lookup. No placement transfer may still own a slot.
    bool extended()const{return ordinary[0]>0 && ordinary[1]>0;}
    void resume(const Heat* scores){
        require(heat && heat==scores && active==limit[0],"ineligible cache resume");
        std::fill_n(held,max_slots,false);
        for(int i=0;i<active;i++){
            require(!busy[i] && (owner[i]<0 || where[owner[i]]==i),"cache still in use");
            stamp[i]=std::max(-1000000,stamp[i]-clock);
        }
        clock=0;hits=saved=uploads=overflow=0;
    }
    // Keep experts out of the history rows of positions [begin, end).
    void hold(int begin,int end){
        for(int i=ordinary[0];i<limit[0];i++)if(begin<to[i] && from[i]<end){
            held[i]=true;
            if(owner[i]>=0){where[owner[i]]=-1;owner[i]=-1;}
        }
    }
    void layer(){++clock;}
    u8* address(int r,int slot)const{
        if(slot<0 || slot>=size())throw std::runtime_error("inactive assist address");
        return dev[r][slot];
    }
    // A prediction must not update hit counters, clocks or eviction order.
    bool present(int id)const{return where[id]>=0;}
    int lookup(int id){
        int slot=where[id];
        if(slot>=0){stamp[slot]=clock;++hits;}
        return slot;
    }
    int place(int id){
        int slot=-1;
        if(heat){
            float best=0;
            for(int j=0;j<size();j++){
                if(busy[j] || held[j] || stamp[j]==clock)continue;
                float score=retention(j);
                if(slot<0 || score<best){best=score;slot=j;}
                if(owner[j]<0)break;
            }
        }else for(int j=0;j<size();j++)
            if(!busy[j] && stamp[j]!=clock && (slot<0 || stamp[j]<stamp[slot]))slot=j;
        if(slot<0){++overflow;return -1;}
        if(owner[slot]>=0)where[owner[slot]]=-1;
        owner[slot]=id;where[id]=slot;stamp[slot]=clock;
        ++uploads;
        return slot;
    }
    // After the two-rank drain, hold the selected source until commit.
    // Other slots can be replaced while the placement queues run.
    int promote(int id){
        int slot=where[id];
        if(slot>=0){
            where[id]=owner[slot]=-1;
            busy[slot]=true;
            ++saved;
        }
        return slot;
    }
    void release(){std::fill_n(busy,max_slots,false);}
};
}
