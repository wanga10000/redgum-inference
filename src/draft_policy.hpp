#pragma once
#include "context_size.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
namespace flash {
// The draft offers at most five tokens. Estimate the amount of work a
// successful prefix would save versus committing the anchor alone. The
// target is always responsible for the actual acceptance decision.
struct DraftPolicy{
    double price=0;
    std::array<double,6> cost{};
    void configure(const char* spec){
        std::istringstream s(spec);
        auto read=[&](double& field){
            if(!(s>>field) || !std::isfinite(field) || field<=0 || field>1000)
                throw std::invalid_argument("invalid draft cost");
        };
        read(price);
        for(double& value:cost){
            char comma=0;
            if(!(s>>comma) || comma!=',')throw std::invalid_argument("missing draft cost");
            read(value);
        }
        if(!(s>>std::ws).eof())throw std::invalid_argument("extra draft costs");
    }
    // A grouped step emits one more token than it accepts from the
    // draft. The draft always computes all five positions, even when
    // fewer are eligible for target verification.
    static int budget(int pos,int remaining,bool tail){
        if(pos<=0 || pos>flash256::capacity-5 || remaining<(tail?2:6))return 0;
        return remaining<6?remaining-1:5;
    }
    // Split four extra rows between two clients. Each row goes to the
    // client whose next draft token is more likely to be committed, using
    // the gap calibration of choose(). A sampled request accepts less
    // often at the same gap. Rows after a weak gap were never scored.
    static std::array<int,2> share(const float* gaps,int rows,const int* caps,const bool* sampled,float threshold){
        constexpr double floor=.45,sampling=.45;
        std::array<int,2> take{};
        double chance[2]={1,1};
        auto next=[&](int i){
            int k=take[i];
            const float* g=gaps+i*rows;
            if(k>=caps[i] || (k && g[k-1]<threshold))return 0.;
            return chance[i]/(1+std::exp((k?1.20:.86)+(sampled[i]?sampling:0)-.65*g[k]));
        };
        while(take[0]+take[1]<4){
            double p[2]={next(0),next(1)};
            int i=p[1]>p[0];
            if(p[i]<floor)break;
            chance[i]=p[i];take[i]++;
        }
        return take;
    }
    int choose(const float* margins,float threshold,int limit=5)const{
        if(limit<0 || limit>5)throw std::invalid_argument("draft candidate limit");
        double best=0,probability=1,value=0;
        int selected=0;
        for(int i=0;i<limit;i++){
            double g=margins[i];
            if(!std::isfinite(g) || g<0)throw std::runtime_error("invalid draft margin");
            if(!price){
                if(g<threshold)break;
                selected=i+1;
                continue;
            }
            // Calibrate first and subsequent conditional acceptance using
            // top-two gaps. Multiplying the probabilities allows rejection
            // of earlier rows to discount the benefit of later rows.
            probability/=1+std::exp((i?1.20:.86)-.65*g);
            value+=price*probability;
            double saved=value-(cost[i+1]-cost[0]);
            if(saved>best){best=saved;selected=i+1;}
            // The first weak candidate was scored. The draft walk skips
            // everything after it, so no later slot may be inspected.
            if(g<threshold)break;
        }
        return selected;
    }
};
}
