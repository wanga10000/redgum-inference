#pragma once
#include "../vision/encoder.h"
#include <fstream>
#include <list>
#include <sstream>
#include <sys/mman.h>
#include "wanga.hpp"

namespace flash {
namespace vit=redgum::vision;
struct VisualRows {
    std::vector<std::shared_ptr<std::vector<Vector>>> owners;
    std::vector<const Vector*> rows;
    std::vector<u8> flags;
    const float* bias=nullptr;
    std::string identity;
    int end=0;
};

// The private frontend supplies canonical BF16 patches and their SHA-256.
// A request holds shared references even if the LRU evicts another span.
class Vision {
    using Result=std::vector<Vector>;
    struct Entry {
        std::string key;
        std::shared_ptr<Result> value;
    };
    std::list<Entry> cache;
    size_t used=0;
    static constexpr size_t capacity=128ull<<20;
    const u8* base;
    const u8* weights;
    static constexpr size_t length=vit::header_bytes+vit::weight_bytes;
public:
    explicit Vision(const char* filename){
        int fd=open(filename,O_RDONLY|O_CLOEXEC);
        struct stat st{};
        require(fd>=0 && !fstat(fd,&st) && st.st_size==off_t(length),"vision file extent");
        void* p;
        if(wanga::func(11)){
            // The driver cannot pin a file mapping, so every upload fails
            // once per block and then falls back. Private pages can be pinned.
            p=mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
            require(p!=MAP_FAILED,"vision memory");
            (void)madvise(p,length,MADV_HUGEPAGE);
            for(size_t at=0;at<length;){
                ssize_t n=pread(fd,static_cast<u8*>(p)+at,length-at,at);
                require(n>0,"vision file read");
                at+=n;
            }
        }else p=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(p!=MAP_FAILED,"vision file mapping");
        base=static_cast<const u8*>(p);
        weights=base+vit::header_bytes;
    }
    ~Vision(){munmap(const_cast<u8*>(base),length);}
    Vision(const Vision&)=delete;
    void read(VisualRows& view,std::istream& header,std::istream& data,FILE* reply,std::span<const int> ids,
              int count,Card& card,u8* workspace){
        static_assert(sizeof(Vector)==hidden*sizeof(u16));
        view.owners.clear();
        view.bias=reinterpret_cast<const float*>(weights+vit::routing_offset);
        view.rows.resize(ids.size());
        view.flags.resize(ids.size());
        int hits=0;
        auto start=std::chrono::steady_clock::now();
        for(int index=0;index<count;index++){
            int pos,h,w;
            std::string digest;
            require(bool(header>>pos>>h>>w>>digest) && digest.size()==64 && pos>=view.end &&
                    h>0 && w>0 && h<=3072 && w<=3072,"vision header");
            int tokens=vit::span(h,w),gh=(h+2)/3,gw=(w+2)/3;
            require(tokens<=1024 && size_t(pos)+tokens<=ids.size(),"vision span");
            std::string key=digest+"/"+std::to_string(h)+"/"+std::to_string(w);
            view.identity+=std::to_string(pos)+":"+key+";";
            auto it=std::find_if(cache.begin(),cache.end(),[&](auto& entry){return entry.key==key;});
            size_t bytes=size_t(h)*w*588*2;
            if(it==cache.end()){
                // Pull bytes only for misses. Discarding a known length with
                // istream::ignore can wait for a lookahead byte on a live pipe.
                fprintf(reply,"patch %d\n",index);
                fflush(reply);
                std::vector<u16> patches(bytes/2);
                require(bool(data.read(reinterpret_cast<char*>(patches.data()),bytes)),"vision input");
                auto result=std::make_shared<Result>(tokens);
                std::vector<Vector> pixels(gh*gw);
                card.select();
                vit::encode(weights,workspace,patches.data(),h,w,pixels.front().data(),card.stream);
                const auto* markers=weights+vit::marker_offset;
                memcpy(result->front().data(),markers,sizeof(Vector));
                memcpy(result->back().data(),markers+sizeof(Vector),sizeof(Vector));
                for(int r=0;r<gh;r++){
                    auto row=result->begin()+1+r*(gw+1);
                    std::copy_n(pixels.begin()+r*gw,gw,row);
                    memcpy(row[gw].data(),markers+2*sizeof(Vector),sizeof(Vector));
                }
                cache.push_front({key,std::move(result)});
                used+=tokens*sizeof(Vector);
                while(used>capacity){
                    used-=cache.back().value->size()*sizeof(Vector);
                    cache.pop_back();
                }
            }else{
                cache.splice(cache.begin(),cache,it);
                hits++;
            }
            view.owners.push_back(cache.front().value);
            for(int t=0;t<tokens;t++){
                require(ids[pos+t]==129264,"expected image placeholder");
                view.rows[pos+t]=&(*view.owners.back())[t];
                view.flags[pos+t]=1;
            }
            view.end=pos+tokens;
        }
        printf("vision count=%d hits=%d elapsed_ms=%.3f cached_bytes=%zu\n",count,hits,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),used);
    }
};
}
