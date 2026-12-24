#pragma once
// Optional changes, each behind its own switch and all off by default.
// WANGA_FUNC_n accepts 0 or 1. See docs/wanga.md.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
namespace wanga {
// Numbers follow the v0.3.0 branch. Missing ones are not part of this branch.
inline constexpr int funcs[]={4,6,7,8,9,10,11,13};
struct Config {
    bool func[16]{};
    static bool read(int n){
        auto key="WANGA_FUNC_"+std::to_string(n);
        const char* v=std::getenv(key.c_str());
        if(!v || !*v || !std::strcmp(v,"0"))return false;
        if(!std::strcmp(v,"1"))return true;
        throw std::runtime_error(key+" must be 0 or 1");
    }
    Config(){for(int n:funcs)if(n)func[n]=read(n);}
};
inline const Config& config(){static const Config c;return c;}
inline bool func(int n){return config().func[n];}
inline void report(){
    std::string s="wanga func=";
    for(int i:funcs)if(func(i))s+=std::to_string(i)+",";
    printf("%s\n",s.c_str());
}
}
