#pragma once
// Optional changes, each behind its own switch and all off by default.
// WANGA_SPEED_n and WANGA_FUNC_n accept 0 or 1. See docs/wanga.md.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
namespace wanga {
struct Config {
    static constexpr int speeds=7,funcs=7;
    bool speed[speeds+1]{},func[funcs+1]{};
    static bool read(const char* kind,int n){
        auto key="WANGA_"+std::string(kind)+"_"+std::to_string(n);
        const char* v=std::getenv(key.c_str());
        if(!v || !*v || !std::strcmp(v,"0"))return false;
        if(!std::strcmp(v,"1"))return true;
        throw std::runtime_error(key+" must be 0 or 1");
    }
    Config(){
        for(int i=1;i<=speeds;i++)speed[i]=read("SPEED",i);
        for(int i=1;i<=funcs;i++)func[i]=read("FUNC",i);
        // A later item may extend the code path of an earlier one.
        [[maybe_unused]] auto needs=[&](int a,int b){
            if(speed[a] && !speed[b])
                throw std::runtime_error("WANGA_SPEED_"+std::to_string(a)+" needs WANGA_SPEED_"+std::to_string(b));
        };
        // dependencies
        needs(5,3);
    }
};
inline const Config& config(){static const Config c;return c;}
inline bool speed(int n){return config().speed[n];}
inline bool func(int n){return config().func[n];}
inline void report(){
    std::string s="wanga speed=",f=" func=";
    for(int i=1;i<=Config::speeds;i++)if(speed(i))s+=std::to_string(i)+",";
    for(int i=1;i<=Config::funcs;i++)if(func(i))f+=std::to_string(i)+",";
    printf("%s%s\n",s.c_str(),f.c_str());
}
}
