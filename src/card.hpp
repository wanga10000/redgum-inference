#pragma once
#include "engram.hpp"
#include "bf16_head.hpp"
#include "device.h"
#include "trunk.h"
#include "wanga.hpp"
#include <memory>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <string_view>

#ifdef FLASH_PEER_PUSH
namespace ds {
void push_attn(State*,const Layer&,int,Stream,int,int,U*,int);
void push_ffn(State*,int,Stream,const U*,U*,int);
}
#endif
namespace flash {
inline void gpu_status(hipError_t e,const char* file,int line){
    if(e!=hipSuccess)throw std::runtime_error(std::string(file)+":"+std::to_string(line)+" "+hipGetErrorString(e));
}
#define HIP_OK(call) ::flash::gpu_status((call),__FILE__,__LINE__)
struct Arena {
    int card;
    ds::Stream stream{};
    std::vector<void*> device,host;
    size_t bytes=0;
    inline static std::mutex guard;
    inline static std::vector<Arena*> all;
    Arena(int r):card(r){
        {std::lock_guard hold(guard);all.push_back(this);}
        select();
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    }
    Arena(const Arena&)=delete;
    void select()const{HIP_OK(hipSetDevice(card));}
    ~Arena(){
        {std::lock_guard hold(guard);std::erase(all,this);}
        if(hipSetDevice(card)!=hipSuccess)return;
        (void)hipStreamSynchronize(stream);
        for(auto p:device)(void)hipFree(p);
        for(auto& x:ranges){
            if(x.memory){(void)hipMemUnmap(x.base,x.size);(void)hipMemRelease(x.memory);}
            (void)hipMemAddressFree(x.base,x.size);
        }
        for(auto p:host)(void)hipHostFree(p);
        (void)hipStreamDestroy(stream);
    }
    // With WANGA_FUNC_13 all memory comes from ranges that can leave the card
    // and return to the same address, so pointers stay valid. Only expert
    // slots ask for memory that comes back empty.
    template<class T>T* allocate(size_t count,bool keep=true){
        void* q=nullptr;
        if(wanga::func(13))q=carve(count*sizeof(T),keep);
        else{HIP_OK(hipMalloc(&q,count*sizeof(T)));device.push_back(q);}
        bytes+=count*sizeof(T);return (T*)q;
    }
    static constexpr size_t page=2ull<<20;
    struct Range{
        u8* base;size_t size,used;bool keep;
        hipMemGenericAllocationHandle_t memory=nullptr;
    };
    std::vector<Range> ranges;
    void attach(Range& x){
        select();
        hipMemAllocationProp kind{};
        kind.type=hipMemAllocationTypePinned;
        kind.location={hipMemLocationTypeDevice,card};
        HIP_OK(hipMemCreate(&x.memory,x.size,&kind,0));
        HIP_OK(hipMemMap(x.base,x.size,0,x.memory,0));
        int cards=0;HIP_OK(hipGetDeviceCount(&cards));
        for(int i=0;i<cards;i++){
            hipMemAccessDesc access{{hipMemLocationTypeDevice,i},hipMemAccessFlagsProtReadWrite};
            HIP_OK(hipMemSetAccess(x.base,x.size,&access,1));
        }
    }
    void detach(Range& x){
        select();
        HIP_OK(hipMemUnmap(x.base,x.size));
        HIP_OK(hipMemRelease(x.memory));
        x.memory=nullptr;
    }
    void* carve(size_t n,bool keep){
        n=(n+4095)&~size_t(4095);
        for(auto& x:ranges)if(x.keep==keep && n<=x.size-x.used){
            x.used+=n;return x.base+x.used-n;
        }
        // Small arenas stay small, large ones grow by 32 MiB.
        const size_t size=std::max((n+page-1)/page*page,page<<std::min<size_t>(ranges.size(),4));
        void* base=nullptr;
        HIP_OK(hipMemAddressReserve(&base,size,0,nullptr,0));
        ranges.push_back({static_cast<u8*>(base),size,n,keep});
        attach(ranges.back());
        return base;
    }
    template<class T>T* pinned(size_t count){
        void* q=nullptr;HIP_OK(hipHostMalloc(&q,count*sizeof(T),hipHostMallocPortable));
        host.push_back(q);return (T*)q;
    }
    template<class T>T* upload(const T* p,size_t n){
        T* out=allocate<T>(n);
        HIP_OK(hipMemcpy(out,p,sizeof(T)*n,hipMemcpyHostToDevice));
        return out;
    }
    template<class T>void get(T* dst,const T* src,size_t n)const{
        HIP_OK(hipMemcpyAsync(dst,src,sizeof(T)*n,hipMemcpyDeviceToHost,stream));
    }
    template<class T>void put(T* dst,const T* src,size_t n)const{
        HIP_OK(hipMemcpyAsync(dst,src,sizeof(T)*n,hipMemcpyHostToDevice,stream));
    }
    void sync()const{
        select();HIP_OK(hipGetLastError());HIP_OK(hipStreamSynchronize(stream));
    }
};
// Only the aggregate storage grows. Kernel indices, masks, positions and
// single-request limits remain bounded by the original 256K geometry.
inline bool enabled_option(const char* name){
    auto setting=std::getenv(name);
    return setting && std::string_view(setting)=="1";
}
inline int history_capacity(){
    if(enabled_option("REDGUM_CONCURRENT") && enabled_option("REDGUM_DOUBLE_HISTORY"))
        return 2*flash256::capacity;
    return flash256::capacity;
}
struct Card: Arena {
    const Model& model;
    ds::Layer layer[layers]{};
    ds::State *a;
    ds::Index* idx;
    ds::Post *work,*mapped_work=nullptr;
    u16* mapped_cold=nullptr;
    u16 *taps=nullptr,*trial_taps=nullptr;
    ds::State* peer_state=nullptr;
    int mode=0,route_opt=0;
#ifdef FLASH_PEER_PUSH
    int push_a=0,push_f=0;
    u16 *inbox=nullptr,*peer_inbox=nullptr;
#endif
    void prepare_link(Card& other_card){
        select();
        int can=0;
        HIP_OK(hipDeviceCanAccessPeer(&can,card,other_card.card));
        if(can){
            auto result=hipDeviceEnablePeerAccess(other_card.card,0);
            if(result==hipErrorPeerAccessAlreadyEnabled)(void)hipGetLastError();
            else HIP_OK(result);
            peer_state=other_card.a;
#ifdef FLASH_PEER_PUSH
            peer_inbox=other_card.inbox;
#endif
        }
        void* addr=nullptr;
        HIP_OK(hipHostGetDevicePointer(&addr,work,0));
        mapped_work=static_cast<ds::Post*>(addr);
        HIP_OK(hipHostGetDevicePointer(&addr,cold,0));mapped_cold=static_cast<u16*>(addr);
        printf("rank=%d peer=%d mapped=%d\n",card,can,int(mapped_work && mapped_cold));
    }
    bool direct()const{return (mode&1) && peer_state;}
    hipGraphExec_t graph[layers]{};
    void capture_routes(){
        if(!peer_state || !mapped_work)throw std::runtime_error("graph needs peer and mapped buffers");
        select();sync();
        for(int l=0;l<layers;l++){
            hipGraph_t description{};
            HIP_OK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
            ds::select_experts(a,layer[l],peer_state->a,stream,mapped_work,route_opt);
            HIP_OK(hipStreamEndCapture(stream,&description));
            auto rc=hipGraphInstantiate(&graph[l],description,nullptr,nullptr,0);
            HIP_OK(hipGraphDestroy(description));
            HIP_OK(rc);
        }
    }
    #include "sync_probe.inc"
    hipEvent_t announced[3]{};
#ifdef FLASH_SIGNAL_PROBE
    // Each rank publishes one monotonic sequence per exchange. Both
    // producers have enqueued their writes before either enqueues a wait.
    int signal_mask=0;
    void* signal_value[2]{};
    uint64_t sequence[2]{};
    bool signals_supported(){
        select();
        int supported=0;
        HIP_OK(hipDeviceGetAttribute(&supported,hipDeviceAttributeCanUseStreamWaitValue,card));
        printf("stream signals rank=%d supported=%d\n",card,supported);
        return supported;
    }
    void signals_init(){
        select();
        for(auto& ptr:signal_value){
            HIP_OK(hipExtMallocWithFlags(&ptr,sizeof(uint64_t),hipMallocSignalMemory));
            device.push_back(ptr);
            HIP_OK(hipStreamWriteValue64(stream,ptr,0,hipStreamWriteValueDefault));
        }
        sync();
    }
#endif
    void setup_exchange(){
        select();
        for(auto& ev:announced)
            if(!ev)HIP_OK(hipEventCreateWithFlags(&ev,hipEventDisableTiming));
    }
    void announce(int slot){
        select();
#ifdef FLASH_SIGNAL_PROBE
        if(signal_mask&(1<<slot)){
            require(slot>=0 && slot<2 && signal_value[slot],"signal slot");
            HIP_OK(hipStreamWriteValue64(stream,signal_value[slot],++sequence[slot],
                                         hipStreamWriteValueDefault));
            return;
        }
#endif
        HIP_OK(hipEventRecord(announced[slot],stream));
    }
    void await_peer(const Card& peer,int slot){
        select();
#ifdef FLASH_SIGNAL_PROBE
        if(signal_mask&(1<<slot)){
            require(slot>=0 && slot<2 && peer.signal_mask==signal_mask &&
                    sequence[slot] && sequence[slot]==peer.sequence[slot],"unbalanced exchange");
            HIP_OK(hipStreamWaitValue64(stream,peer.signal_value[slot],sequence[slot],hipStreamWaitValueGte));
            return;
        }
#endif
        HIP_OK(hipStreamWaitEvent(stream,peer.announced[slot],0));
    }
    ~Card(){
        if(hipSetDevice(card)!=hipSuccess)return;
        (void)hipStreamSynchronize(stream);
        if(completed)(void)hipEventDestroy(completed);
        for(auto ev:announced)if(ev)(void)hipEventDestroy(ev);
        for(auto g:graph)if(g)(void)hipGraphExecDestroy(g);
    }
    u16 *partial,*ffn_result,*other,*cold,*input,*ngram;
    float *logits;
    const float* outnorm;
    ds::Quant lmhead;
    std::vector<float> lut;
    std::unique_ptr<GpuTeam,decltype(&free_team)> hot{nullptr,free_team};
    explicit Card(const Model& m,int rank):Arena(rank),model(m),lut(65536){
#ifdef FLASH_PEER_PUSH
        inbox=allocate<u16>(hidden*2);
#endif
        idx=allocate<ds::Index>(1);
        a=allocate<ds::State>(1);work=pinned<ds::Post>(1);
        input=pinned<u16>(hidden);ngram=pinned<u16>(6144);
        partial=pinned<u16>(hidden);ffn_result=pinned<u16>(hidden);other=allocate<u16>(hidden);cold=pinned<u16>(6*hidden);
        logits=pinned<float>(64640);
        outnorm=raw<float>("output_norm.weight",2,hidden);
        lmhead=dense("output.weight",rank*64640,64640);
    }
    template<class T>const T* raw(std::string name,u32 fmt,size_t n){
        auto v=plain<T>(model,name,fmt,n);
        return upload(v.data(),n);
    }
    // Transfer only this rank's contiguous row bands and whole quantization groups.
    ds::Quant dense(std::string key,int row=0,int n=0,int start=0,int width=0,int second=-1){
        const auto& w=model.weight(key);
        Matrix q(model,key);
        if(!width)width=q.width;
        if(!n)n=q.rows;
        require(row>=0 && row+n<=q.rows && n>0 && start>=0 && start+width<=q.width &&
                width>0 && !(start%256) && !(width%256) && (second<0 || second+n<=q.rows),"matrix slice "+key);
        int rows=n*(1+(second>=0));
        auto sub=[&](const std::vector<u8>& bytes)->const u8*{
            if(bytes.empty())return nullptr;
            size_t stride=bytes.size()/q.rows,offset=start*stride/q.width,len=width*stride/q.width;
            require(len && stride*q.rows==bytes.size() && offset+len<=stride,"matrix plane stride");
            if(width==q.width && second<0)return upload(bytes.data()+row*stride,len*rows);
            std::vector<u8> tmp(len*rows);
            for(int i=0;i<rows;++i){
                int src=i<n?row+i:second+(i-n);
                memcpy(tmp.data()+len*i,bytes.data()+stride*src+offset,len);
            }
            return upload(tmp.data(),tmp.size());
        };
        if(q.native){
            if(q.bfloat && key=="output.weight" && !std::getenv("DS_RAW_HEAD")){
                require(start==0 && width==hidden && second<0,"BF16 head slice");
                auto input=std::span<const u8>(q.q).subspan(size_t(row)*width*2,size_t(rows)*width*2);
                PackedHead head;
                if(head.encode(input)){
                    head.verify(input);
                    printf("rank=%d exact BF16 head round trip, %d rows\n",card,rows);
                    return {width,rows,ds::bf16_head,upload(head.data.data(),head.data.size()),nullptr,nullptr,
                            upload(head.exceptions.data(),head.exceptions.size()),nullptr};
                }
            }
            auto codes=sub(q.q);
            if(q.bfloat)return {width,rows,ds::bf16_matrix,codes,nullptr,nullptr,nullptr,nullptr};
            require(!(row%32) && !(n%32) && (second<0 || !(second%32)),"unaligned scale tile");
            std::vector<u8> scales(size_t(rows/32)*(width/32));
            for(int i=0;i<rows;i+=32){
                int src=i<n?row+i:second+i-n;
                memcpy(scales.data()+size_t(i/32)*(width/32),
                       q.sc.data()+size_t(src/32)*(q.width/32)+start/32,width/32);
            }
            return {width,rows,ds::mx8,codes,upload(scales.data(),scales.size()),nullptr,nullptr,nullptr};
        }
        require(w.count==(q.q8?2u:q.q5?5u:3u),"plane count");
        return {width,rows,q.q8?8:q.q5?5:6,sub(q.q),sub(q.sc),sub(q.minimum),(const u16*)sub(q.f16),(const u16*)sub(q.bias)};
    }
    void load(int l){
        select();
        auto& w=layer[l];w.index=l;
        std::string p="blk."+std::to_string(l)+".";
        auto fp=[&](std::string k,int n){return raw<float>(p+k,2,n);};
        auto link=[&](std::string part){
            std::string stem="hc_"+part+"_";
            return ds::Link{fp(stem+"fn.weight",24*4*hidden),fp(stem+"scale.weight",3),
                fp(stem+"base.weight",24),fp(part+"_norm.weight",hidden)};
        };
        w.attn=link("attn");w.ffn=link("ffn");
        w.qa=dense(p+"attn_q_a.weight");
        w.qb=dense(p+"attn_q_b.weight",card*16384,16384);
        w.kv=dense(p+"attn_kv.weight");
        for(int i=0;i<4;i++)w.oa[i]=dense(p+"attn_output_a.g"+std::to_string(i+card*4)+".weight");
        w.ob=dense(p+"attn_output_b.weight",0,hidden,card*4096,4096);
        int start=card?1280:0,n=card?1024:1280;
        w.shared_width=n;
        w.gu=dense(p+"ffn_gate_up_shexp.weight",start,n,0,hidden,2304+start);
        w.down=dense(p+"ffn_down_shexp.weight",0,hidden,start,n);
        w.qr_norm=fp("attn_q_a_norm.weight",1280);
        w.kv_norm=fp("attn_kv_a_norm.weight",512);
        w.sink=fp("attn_sinks.weight",64)+32*card;
        // Only accept weights that expand to the exact original bits.
        // The full and compact copies coexist only in comparison tests.
        if(auto mode=std::getenv("DS_COMPACT_ROUTER")){
            w.router_mode=std::stoi(mode);
            require(w.router_mode>=0 && w.router_mode<=3,"router layout");
            auto values=plain<float>(model,p+"glm_router.weight",2,hidden*experts);
            std::vector<u16> bf(values.size());
            for(size_t i=0;i<values.size();i++){
                auto bits=std::bit_cast<u32>(values[i]);
                if(bits&65535u)throw std::runtime_error("router requires full precision");
                bf[i]=bits>>16;
            }
            w.router_bf=upload(bf.data(),bf.size());
            if(!w.router_mode)w.router=upload(values.data(),values.size());
            if(!l)printf("rank=%d exact BF16 router mode=%d\n",card,w.router_mode);
        }else w.router=fp("glm_router.weight",hidden*experts);
        w.correction=fp("glm_router.correction",experts);
        w.ring=allocate<u16>(128*512);
        if(l==1 || l==14){
            w.ngram=dense(p+"engram_kv.weight");w.gate=fp("engram_gate.weight",4*hidden);
        }
        if(l==2||l==8||l==14||l==20){
            int rows=l==20?512:1024;
            w.compressor=raw<u16>(p+(l==20?"attn_compressor_kv.weight":"attn_compressor_kvg.weight"),3,rows*hidden);
            w.compress_norm=fp("attn_compressor_norm.weight",512);
            int n=history_capacity()/(l==20?1:2);
            w.ik=raw<u16>(p+"indexer.attn_k.weight",3,128*512);
            w.inorm=fp("indexer.k_norm.weight",128);
            w.keys=allocate<u16>(128*n);
            w.compressed=allocate<u16>(512*n);w.pair=allocate<float>(1024);
        }else if(l>2){
            w.keys=layer[l-1].keys;
            w.compressed=layer[l-1].compressed;
        }
        w.idx=idx;
        if(w.compressor || (l>20 && l%4==0)){
            w.iq=raw<u16>(p+"indexer.attn_q_b.weight",3,4096*1280);
            w.iweights=raw<u16>(p+"indexer.proj.weight",3,32*hidden);
        }
        require(w.qa.rows==1280 && w.qa.width==hidden && w.qb.width==1280 && w.kv.rows==512 &&
                w.kv.width==hidden && w.ob.rows==hidden,"attention geometry");
        for(auto& mat:w.oa)require(mat.width==4096 && mat.rows==1024,"group geometry");
    }
    void stripe_weights(int mask,bool check=false){
        select();
        std::unique_ptr<Arena> scratch;
        u16 *original=nullptr,*updated=nullptr;
        u8* copy=nullptr;
        int* error=nullptr;
        size_t compared=0;
        if(check){
            scratch=std::make_unique<Arena>(card);
            original=scratch->allocate<u16>(8<<20);
            updated=scratch->allocate<u16>(8<<20);
            copy=scratch->allocate<u8>(8<<20);
            error=scratch->allocate<int>(1);
            HIP_OK(hipMemsetAsync(error,0,sizeof(int),stream));
        }
        auto apply=[&](ds::Quant& w){
            if(check && (w.bits==5 || w.bits==6) && ((mask>>(w.bits-5))&1)){
                require(!w.striped,"already striped");
                ds::verify_stripe(w,stream,copy,original,updated,error);
                compared+=size_t(w.width)*w.rows;
            }
            if(w.bits==5 || w.bits==6)ds::stripe(w,stream,(mask>>(w.bits-5))&1);
        };
        apply(lmhead);
        for(auto& item:layer){
            apply(item.qa);apply(item.qb);apply(item.kv);
            for(auto& q:item.oa)apply(q);
            apply(item.ob);apply(item.gu);apply(item.down);apply(item.ngram);
        }
        sync();
        if(check){
            int mismatch=1;
            HIP_OK(hipMemcpy(&mismatch,error,sizeof(int),hipMemcpyDeviceToHost));
            require(compared && !mismatch,"dense expansion mismatch");
            printf("stripe PASS rank=%d values=%zu mask=%d\n",card,compared,mask);
        }
    }
    void allocate_cache(int capacity){
        select();size_t available=0,total=0;
        HIP_OK(hipMemGetInfo(&available,&total));
        fprintf(stderr,"rank %d static %.2f GiB, %.2f GiB free, slots %d\n",card,bytes/1073741824.,available/1073741824.,capacity);
        require(available>size_t(capacity)*mx::Active::unit+(512ull<<20),"VRAM margin");
        auto slots=allocate<u8>(size_t(capacity)*mx::Active::unit,false);
        hot.reset(create_team(card,capacity,lut.data(),slots));
    }
    void start(const Vector& x){
        select();std::copy(x.begin(),x.end(),input);
        put(a->x,input,hidden);ds::begin(a,stream);
    }
    void attention(int l,int pos,const Engram::Embedding* data,int wake=0){
        select();
        if(data){std::copy(data->begin(),data->end(),ngram);put(a->ngram,ngram,6144);}
        if(taps && l>=37)ds::capture_mean(taps,a,l-37,pos,1,stream);
#ifdef FLASH_PEER_PUSH
        if(push_a){
            require(direct() && peer_inbox && !wake,"push attention setup");
            ds::push_attn(a,layer[l],pos,stream,mode,route_opt,peer_inbox,push_a);
            return;
        }
#endif
        ds::pre_attention(a,layer[l],pos,stream,mode,route_opt,wake>=3?announced[2]:nullptr,wake);if(!direct())get(partial,a->a,hidden);
    }
    void route(int l,const u16* peer){
        select();
        if(!direct())put(other,peer,hidden);
        if((mode&8) && (mode&3)==3 && graph[l]){
            HIP_OK(hipGraphLaunch(graph[l],stream));
            return;
        }
        auto from=direct()?peer_state->a:other;
#ifdef FLASH_PEER_PUSH
        if(push_a)from=inbox;
#endif
        ds::select_experts(a,layer[l],from,stream,(mode&2)?mapped_work:nullptr,route_opt);
        if(!(mode&2))get(work,&a->work,1);
    }
    void shared(int l){
        select();
        ds::shared_expert(a,layer[l],device_lut(hot.get()),stream,route_opt);
    }
    void issue(int l,const int* ids,int n,bool shared_queued=false){
        select();
        if(!shared_queued)shared(l);
        if(n)hot_experts(hot.get(),ids,n,a->work.x,&a->gpu[0][0],stream);
    }
    void gather(int count,int mask){
        select();
        if(count && !(mode&4))put(&a->all[0][0],cold,count*hidden);
#ifdef FLASH_PEER_PUSH
        if(push_f){
            require(direct() && peer_inbox,"push gather setup");
            ds::push_ffn(a,mask,stream,(mode&4)?mapped_cold:nullptr,peer_inbox+hidden,push_f);
            return;
        }
#endif
        ds::combine(a,mask,stream,(mode&4)?mapped_cold:nullptr);
        if(!direct())get(ffn_result,a->ffn,hidden);
    }
    void finish(const u16* peer){
        select();if(!direct())put(other,peer,hidden);
        auto from=direct()?peer_state->ffn:other;
#ifdef FLASH_PEER_PUSH
        if(push_f)from=inbox+hidden;
#endif
        ds::finish_experts(a,from,stream);
    }
    void output(){
        select();ds::head(a,outnorm,lmhead,stream);get(logits,a->logits,64640);
    }
};
}
