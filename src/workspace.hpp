#pragma once
#include "wanga.hpp"
#include "resident.hpp"
#include "backup_pages.hpp"
#include "draft_mirror.hpp"
namespace flash {
// One fixed device arena serves normal prompts. For a larger batch the
// second span borrows the tail of the expert allocation until prefill
// ends. The placement map never changes while these slots are borrowed.
struct Workspace {
    static constexpr size_t stride=Resident::stride;
    const bool reuse=std::getenv("DS_REUSE_PROMPT")!=nullptr;
    const size_t fixed=(reuse?256ull:1220ull)<<20;
    const int limit=reuse?336:232;
    bool verified=false;
    Card& c;
    u8 *base=nullptr,*tail=nullptr;
    Pool backup;
    u8* draft=nullptr;
    const spark::Mirror* mirror=nullptr;
    static constexpr size_t chunk=4*stride;
    void borrow_draft(u8* device,const spark::Mirror& file,size_t bytes){
        require(!saved && device && bytes>=limit*stride,"draft workspace bounds");
        draft=device;mirror=&file;
    }
    size_t used=0,extra=0,written=0,retained=0;
    // All prompt layouts borrow a prefix of the same immutable draft
    // expert region. A later, smaller chunk cannot shrink this watermark.
    size_t deferred=0;
    void defer(){
        require(saved && draft && tail==draft,"only draft workspace can be deferred");
        deferred=std::max(deferred,extra);
        saved=false;
    }
    size_t room=std::getenv("DS_DRAFT_RAM")?44*chunk:0;
    // WANGA_SPEED_1. Blocks kept in host RAM have their own pages. Pin each
    // one when it is first filled, so all uploads can be queued without a
    // staging copy. Unpinned blocks still work through the driver's path.
    size_t pinned=0;
    void pin(size_t off){
        if(off!=pinned || off+chunk>room)return;
        if(hipHostRegister(backup.base+off,chunk,hipHostRegisterDefault)==hipSuccess)pinned+=chunk;
        else (void)hipGetLastError();
    }
    void unpin(){
        for(;pinned;pinned-=chunk)(void)hipHostUnregister(backup.base+pinned-chunk);
    }
    ~Workspace(){unpin();}
    void conserve(){
        unpin();
        // No retained data is required for correctness. Return to the
        // fixed-size SSD path if memory is tight before the next save.
        if(draft && room){
            room=retained=written=0;
            require(!madvise(backup.base,backup.length,MADV_DONTNEED),"release draft cache");
        }
    }
    int end,first;
    bool saved=false;
    explicit Workspace(Card& card,int slots):c(card),end(slots),first(slots){
        require(end>limit,"insufficient slots");
        base=c.allocate<u8>(fixed);
        backup.allocate(c.card,limit*stride,room!=0);
    }
    template<class T>void take(T*& ptr,size_t count){
        size_t n=(count*sizeof(T)+255)&~size_t(255);
        if(used+n<=fixed){
            ptr=reinterpret_cast<T*>(base+used);
            used+=n;
        }else{
            require(extra+n<=limit*stride,"wide workspace capacity");
            ptr=reinterpret_cast<T*>(tail+extra);
            extra+=n;
        }
    }
    // Group large matrices first. A pointer stays fixed throughout
    // the request, including when the final chunk is shorter.
    void layout(ds::Prompt& p,size_t n){
        require(!saved && n && n<=16384,"workspace reset");
        used=extra=0;
        tail=draft?draft:const_cast<u8*>(resident_slot(c.hot.get(),end-limit));
        take(p.scratch,n*hidden*chosen);
        take(p.f,n);
        take(p.query,n*16384);
        take(p.keep,n*flash256::mask_words);
        take(p.x,n*6144);
        take(p.partial,n*hidden);
        take(p.peer,n*hidden);
        take(p.temp,n*4096);
        take(p.low,n*1280);
        take(p.selected,n*512);
        take(p.score,n*experts);
        take(p.window,(n+128)*512);
        take(p.route,n);
        take(p.items,n*chosen);
        first=end-limit;
        extra=((extra+stride-1)/stride)*stride;
    }
    const u8* original(int id)const{
        if(draft || id<first || id>=first+int(extra/stride))return nullptr;
        require(saved,"expert snapshot missing");
        return backup.base+size_t(id-first)*stride;
    }
    size_t host_needed()const{
        require(extra<=backup.length,"workspace backup size");
        return additional_backup_bytes(backup.base,draft?std::min(std::max(extra,deferred),room+chunk):extra,written);
    }
    void save(){
        if(!extra)return;
        if(draft){saved=true;return;}
        c.select();
        for(size_t i=0;i<extra;i+=stride*8)c.get(backup.base+i,tail+i,std::min(extra-i,stride*8));
        c.sync();saved=true;written=std::max(written,extra);
    }
    void restore(){
        if(deferred){
            require(draft && tail==draft,"lost draft workspace");
            extra=std::max(deferred,saved?extra:size_t{0});
            deferred=0;
            saved=true;
        }
        if(!saved)return;
        c.select();
        bool check=std::getenv("DS_CHECK_RESTORE") || (std::getenv("DS_VERIFY_LOAN") && !verified);
        std::vector<u8> verify(check?stride:0);
        auto compare=[&](const u8* source,size_t off,size_t bytes){
            for(size_t j=0;j<bytes;j+=stride){
                c.get(verify.data(),tail+off+j,stride);c.sync();
                require(!memcmp(verify.data(),source+j,stride),"expert restoration mismatch");
            }
        };
        if(draft){
            // Reuse a bounded, page-aligned scratch buffer. Wait before
            // overwriting host pages or comparing the uploaded bytes.
            for(size_t i=0;i<extra;i+=chunk){
                size_t n=std::min(extra-i,chunk);
                // Cache only the immutable beginning of the mirror in
                // host RAM. Later blocks share one direct-I/O buffer.
                size_t off=std::min(i,room);
                u8* host=backup.base+off;
                if(i+n>retained)mirror->read(c.card,i,host,n);
                if(i<room)retained=std::max(retained,i+n);
                const bool own=wanga::speed(1) && i+chunk<=room;
                if(own)pin(off);
                c.put(tail+i,host,n);
                // The shared block is overwritten by the next read.
                if(!own || check)c.sync();
                if(check)compare(host,i,n);
                written=std::max(written,off+n);
            }
            c.sync();
        }else{
            for(size_t i=0;i<extra;i+=stride*8)c.put(tail+i,backup.base+i,std::min(extra-i,stride*8));
            c.sync();
            if(check)compare(backup.base,0,extra);
        }
        if(check){
            verified=true;
            printf("restored rank=%d bytes=%zu PASS\n",c.card,extra);
        }
        saved=false;
    }
};
}
