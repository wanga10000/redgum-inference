#pragma once
#include "resident.hpp"
#include "batch.h"
#include "turn_markers.hpp"
#include "wanga.hpp"
#include <climits>
#include <span>
namespace flash {
// One resident token history. Nonwrapping keys stay on the cards. A mark
// preserves the state that can be overwritten by later tokens. All reuse
// requires literal token equality, including the rendered tool schemas.
class PrefixCache {
    static constexpr int window=128, ring=window*512, taps=window*3*hidden, scores=64640;
    struct Data {
        u16 *rings=nullptr,*means=nullptr;
        float *pairs=nullptr;
        std::vector<float> logits;
    };
    struct Mark {
        int n=0,best=-1;
        Data rank[2];
    };
    static constexpr int slots=10;
    std::vector<Mark> marks;
    std::vector<int> history;
    std::string visual_key;
    Runner& run;
    struct Cut {int end; Mark* mark;};
    std::vector<Cut> cuts;
    int protected_rows=0,protected_from=0;
    // WANGA_FUNC_15. Compressed rows stay valid up to the first difference,
    // the windows only at a checkpoint. Reading the last tokens before the
    // difference again rebuilds the windows. Starts there, 0 without one.
    static constexpr int worthwhile=1024;
    int replay=0;
    std::vector<u16> saved[2];

    // WANGA_FUNC_6. Image positions share one placeholder ID, so equal IDs
    // do not prove equal images. Return where the first difference starts.
    static constexpr int image_id=129264;
    static int visual_limit(const std::string& a,const std::string& b){
        if(a==b)return INT_MAX;
        size_t at=0;
        for(;;){
            auto end=a.find(';',at);
            if(end==std::string::npos || b.find(';',at)!=end || a.compare(at,end-at,b,at,end-at))break;
            at=end+1;
        }
        auto position=[&](const std::string& s){return at<s.size()?std::stoi(s.substr(at)):INT_MAX;};
        return std::min(position(a),position(b));
    }

    // Tokens at the start of a request with the same IDs and images.
    static int matching(std::span<const int> a,const std::string& a_key,std::span<const int> b,const std::string& b_key){
        int n=std::mismatch(a.begin(),a.end(),b.begin(),b.end()).first-a.begin();
        return std::min(n,wanga::func(6)?visual_limit(a_key,b_key):a_key==b_key?INT_MAX:0);
    }

    template<class T>static void copy(Card& c,T* dst,const T* src,size_t n){
        HIP_OK(hipMemcpyAsync(dst,src,n*sizeof(T),hipMemcpyDeviceToDevice,c.stream));
    }
    Mark& assign(int pos,int best){
        Mark* dst=nullptr;
        for(auto& m:marks){
            if(m.n==pos){dst=&m;break;}
            if((!anchor || m.n!=anchor) && (!dst || m.n<dst->n))dst=&m;
        }
        dst->n=pos;dst->best=best;
        return *dst;
    }
    void restore(Mark& m){
        run.tokens.assign(history.begin(),history.begin()+m.n);
        run.both([&](int r){
            auto& d=m.rank[r];auto& c=*run.c[r];c.select();
            for(int l=0;l<layers;l++)copy(c,c.layer[l].ring,d.rings+l*ring,ring);
            if(m.n&1)for(int i=0;i<3;i++)copy(c,c.layer[2+6*i].pair,d.pairs+1024*i,1024);
            if(c.taps)copy(c,c.taps,d.means,taps);
            if(m.best>=0)std::copy_n(d.logits.data(),scores,c.logits);
        });
    }
    // A small, unrelated title or summary must not evict a long chat.
    // Preserve only compressed rows that the short request could touch.
    void protect(bool store){
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            auto& buf=saved[r];
            require(protected_from>=0 && !(protected_from&1) && protected_rows>protected_from,
                    "backup range");
            if(store)buf.resize(size_t(protected_rows-protected_from)*1600);
            size_t at=0;
            for(int i:{2,8,14,20}){
                int ratio=i==20?1:2;
                int first=protected_from/ratio;
                int count=protected_rows/ratio-first;
                auto transfer=[&](u16* data,size_t n){
                    require(at+n<=buf.size(),"short request history backup");
                    if(store)c.get(buf.data()+at,data,n);
                    else c.put(data,buf.data()+at,n);
                    at+=n;
                };
                transfer(c.layer[i].compressed+first*512,count*512);
                transfer(c.layer[i].keys+first*128,count*128);
            }
        });
    }
    // A parked conversation owns its compressed rows and up to three
    // independently restorable checkpoints. No extra card allocations.
    int anchor=0;
    struct Frame {
        int n,best;
        struct Host {
            std::vector<u16> rings,means;
            std::vector<float> pairs,logits;
        } rank[2];
    };
    struct Branch {
        std::vector<int> ids;
        std::string visual_key;
        std::vector<u16> rows[2];
        std::vector<Frame> frames;
    };
    std::vector<Branch> parked;
    void transfer(Branch& b,bool store){
        int n=int(b.ids.size());
        if(!store){
            for(auto& m:marks)m.n=0;
            for(auto& f:b.frames)assign(f.n,f.best);
        }
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            auto move=[&](auto* dev,auto* host,size_t count){
                if(store)c.get(host,dev,count);
                else c.put(dev,host,count);
            };
            auto& rows=b.rows[r];
            if(store)rows.resize(size_t(n)*1600);
            size_t at=0;
            for(int i:{2,8,14,20}){
                size_t count=n/(i==20?1:2);
                move(c.layer[i].compressed,rows.data()+at,count*512);at+=count*512;
                move(c.layer[i].keys,rows.data()+at,count*128);at+=count*128;
            }
            for(auto& f:b.frames){
                auto* m=std::find_if(marks.data(),marks.data()+marks.size(),[&](auto& a){return a.n==f.n;});
                require(m!=marks.data()+marks.size(),"missing branch checkpoint");
                auto& h=f.rank[r];auto& d=m->rank[r];
                auto buffer=[&](auto* dev,auto& host,size_t count){
                    if(store)host.resize(count);
                    move(dev,host.data(),count);
                };
                buffer(d.rings,h.rings,ring*layers);
                if(c.taps)buffer(d.means,h.means,taps);
                if(f.n&1)buffer(d.pairs,h.pairs,3072);
                if(f.best>=0){
                    if(store)h.logits=d.logits;
                    else d.logits=h.logits;
                }
            }
        });
    }
    int preview_rows=0,preview_end=0;
    int saved_rows=0;
    void park(){
        int minimum=enabled_option("REDGUM_CONCURRENT")?32:96;
        if(!anchor || int(history.size())-saved_rows<anchor+minimum || history.size()>32768)return;
        if(Guard::kb("MemAvailable:")*1024<14*GiB+300*1024*1024)return;
        int last=0,prompt=0;
        for(auto& m:marks){
            last=std::max(last,m.n);
            if(m.best>=0)prompt=std::max(prompt,m.n);
        }
        if(last<=anchor)return;
        if(parked.size()>=(marks.size()<slots?1u:3u))parked.erase(parked.begin());
        auto& b=parked.emplace_back();
        b.ids=history;b.visual_key=visual_key;
        for(auto& m:marks)if(m.n && (m.n==anchor || m.n==last || m.n==last-saved_rows || m.n==prompt))
            b.frames.push_back(Frame{m.n,m.best,{}});
        transfer(b,true);
    }
public:
    // Side requests leave an earlier conversation alive beyond the
    // backed-up prefix. Protect its entire history, even on a tiny query.
    bool protects_history()const{return protected_rows!=0;}
    bool replays(int start)const{return replay && start==replay;}
    // Take over the tokens of another chat. The caller copies their rows.
    int adopt(const PrefixCache& from,int available){
        clear();
        history=from.history;
        history.resize(std::min<int>(history.size(),available)&~1);
        visual_key=from.visual_key;
        return int(history.size());
    }
    bool short_question(int length)const{
        return !protected_rows && anchor>=2048 && length>anchor && length-anchor<=256;
    }
    // Only live device marks need to keep compressed rows across turns.
    // Parked host branches are checked against the next reservation before
    // any transfer. A large unused generation allowance is not a prefix.
    int device_extent()const{
        int end=0;
        for(auto& m:marks)end=std::max(end,m.n);
        return (end+127)&~127;
    }
    void restrict_to(int available){
        // Host backups can restore more rows than the caller's new request.
        if(int(history.size())>available)clear();
        else std::erase_if(parked,[&](const Branch& b){return int(b.ids.size())>available;});
    }
    void clear(){
        require(!protected_rows,"active protected request");
        cuts.clear();
        history.clear();visual_key.clear();parked.clear();anchor=0;saved_rows=0;preview_rows=0;
        for(auto& m:marks)m.n=0;
    }
    explicit PrefixCache(Runner& r,bool compact=false):marks(compact?wanga::func(10)?5:4:slots),run(r){
        for(auto& m:marks)for(int j=0;j<2;j++){
            auto& c=*run.c[j];c.select();auto& d=m.rank[j];
            d.rings=c.allocate<u16>(ring*layers);
            d.pairs=c.allocate<float>(1024*3);
            if(c.taps)d.means=c.allocate<u16>(taps);
            d.logits.resize(scores);
        }
        printf("prefix enabled checkpoints=%zu\n",marks.size());
    }
    // An exact prompt hit needs its logits as well as attention state.
    // Intermediate marks and generated histories never provide logits.
    int begin(std::span<const int> ids,int limit,int& best,const std::string& key={},int image_end=0){
        cuts.clear();
        run.tokens.clear();
        replay=0;
        int length=int(ids.size());
        int common=std::mismatch(history.begin(),history.end(),ids.begin(),ids.end()).first-history.begin();
        const bool partial=wanga::func(6);
        // Prefill can resume at a text position before an image.
        auto usable=[&](int n,int best,int same){
            return n && n<=same && (n<length || best>=0) &&
                   (n>=image_end || (partial && ids[n]!=image_id));
        };
        const int same=matching(history,visual_key,ids,key);
        if(partial)common=same;
        Mark* hit=nullptr;
        for(auto& m:marks)if(usable(m.n,m.best,same) && (!hit || m.n>hit->n))hit=&m;
        int depth=hit?hit->n:0,chosen_index=-1;
        const int resume=(std::min(same,length-1)&~1)-window;
        if(wanga::func(15) && resume-depth>=worthwhile)depth=replay=resume;
        for(int i=0;i<int(parked.size());i++){
            auto& b=parked[i];
            const int same=matching(b.ids,b.visual_key,ids,key);
            for(auto& f:b.frames)if(f.n>depth && usable(f.n,f.best,same)){
                depth=f.n;chosen_index=i;
            }
        }
        if(chosen_index>=0){
            replay=0;
            auto b=std::move(parked[chosen_index]);
            parked.erase(parked.begin()+chosen_index);
            park();
            transfer(b,false);
            history=std::move(b.ids);
            common=std::mismatch(history.begin(),history.end(),ids.begin(),ids.end()).first-history.begin();
            hit=std::find_if(marks.data(),marks.data()+marks.size(),[&](auto& m){return m.n==depth;});
            require(hit!=marks.data()+marks.size(),"restore branch depth");
        }else if(enabled_option("REDGUM_CONCURRENT") && !image_end && hit && anchor>=2048 &&
                 depth==anchor && length>anchor && length-anchor<=128 &&
                 int(history.size())>length+12 && int(history.size())-anchor<=4096){
            // A short side question shares the saved tool prefix. Preserve
            // all marks and back up only the suffix it might overwrite.
            // The even anchor is a valid boundary for all four compressors.
            protected_from=anchor;
            protected_rows=std::min<int>(length+limit,history.size());
            protect(true);
            restore(*hit);
        }else if(length>=2048 && anchor && depth<=anchor && common<=anchor+8)park();
        if(!hit && !image_end && length<2048 && history.size()>=2048 && length+limit<=32768){
            replay=0;
            protected_rows=std::min<int>(length+limit,history.size());
            protect(true);
        }else if(!protected_rows){
            visual_key=key;
            // The first user marker follows the common system and tool
            // instructions. Cut on an even position for compressed pairs.
            auto user=std::find(ids.begin(),ids.end(),128803);
            anchor=user!=ids.end() && user-ids.begin()>=2048 ? (int(user-ids.begin())+1)&~1 : 0;
            int keep=hit?hit->n:0;
            for(auto& m:marks)if(m.n>keep)m.n=0;
            if(replay)run.tokens.assign(history.begin(),history.begin()+replay);
            else if(hit){restore(*hit);if(hit->n==length)best=hit->best;}
        }
        printf("prefix input=%d common=%d reused=%zu suffix=%zu protected=%d parked=%zu switched=%d anchor=%d replay=%d\n",
               length,common,run.tokens.size(),ids.size()-run.tokens.size(),protected_rows,parked.size(),chosen_index>=0,anchor,replay);
        return int(run.tokens.size());
    }
    void plan(int start,int n){
        cuts.clear();
        // The windows are complete again at the first difference. Keep them.
        if(replays(start))cuts.push_back({start+window,&assign(start+window,-1)});
        if(protected_rows || n<256)return;
        // Reserve one independent slot for the shared system and tools.
        if(anchor>=start+window && anchor<start+n)cuts.push_back({anchor,&assign(anchor,-1)});
        const int end=start+n,tail=((end-1)/window)*window;
        if(marks.size()<slots){ // Small caches keep the anchor and request boundaries.
            // WANGA_FUNC_10. The next turn of a thinking chat differs at the
            // final <think>, so also keep one checkpoint just before the end.
            if(wanga::func(10) && tail>=start+window && tail!=anchor)cuts.push_back({tail,&assign(tail,-1)});
            return;
        }
        int first=std::max(start+window,tail-6*2048);
        for(int i=(first+2047)/2048*2048;i<tail;i+=2048)
            if(i!=anchor)cuts.push_back({i,&assign(i,-1)});
        if(tail>=start+window && tail!=anchor)cuts.push_back({tail,&assign(tail,-1)});
    }
    void capture(Card& c,ds::Prompt p,int l)const{
        for(auto& cut:cuts){
            auto& d=cut.mark->rank[c.card];
            int row=cut.end-p.start;
            // p.window starts with the previous 128 keys. The source
            // slice ends just before cut.end, with oldest row first.
            int offset=(cut.end%window)*512;
            auto* src=p.window+size_t(row)*512;
            auto* dst=d.rings+l*ring;
            copy(c,dst+offset,src,ring-offset);
            if(offset)copy(c,dst,src+ring-offset,offset);
            if(c.taps && l>=37){
                p.n=row;ds::capture_prompt_mean(d.means,p,l-37,c.stream);
            }
        }
    }
    bool may_preview()const{
        return !protected_rows && anchor>=2048;
    }
    void snapshot(int best,int trial_start=-1){
        int n=int(run.tokens.size());
        if(protected_rows || (n<256 && visual_key.empty()))return;
        auto& m=assign(n,best);
        run.both([&](int r){
            auto& d=m.rank[r];auto& c=*run.c[r];c.select();
            for(int l=0;l<layers;l++)copy(c,d.rings+l*ring,c.layer[l].ring,ring);
            if(n&1)for(int i=0;i<3;i++)copy(c,d.pairs+1024*i,c.layer[2+6*i].pair,1024);
            if(c.taps)copy(c,d.means,c.taps,taps);
            if(trial_start>=0 && c.taps)
                ds::publish_mean(d.means,c.trial_taps,trial_start,n-trial_start,c.stream);
            if(best>=0)std::copy_n(c.logits,scores,d.logits.data());
        });
    }
    // Keep a separate checkpoint for the literal marker sequence.
    // Never publish tentative draft means to the active ring here.
    void preview(int start,int extra){
        int end=int(run.tokens.size());
        require(may_preview() && !preview_rows && extra>=1 && extra<=2 &&
            end-start>extra && end-start<=6 && run.tokens[end-extra]==TurnMarkers::end &&
            (extra==1 || run.tokens.back()==TurnMarkers::user),"invalid marker preview");
        snapshot(-1,start);
        preview_rows=extra;preview_end=end;
    }
    void finish(int prompt){
        if(protected_rows){protect(false);protected_rows=protected_from=0;return;}
        // Also inside a prompt, when the client has stopped it (WANGA_FUNC_16).
        if(int(run.tokens.size())!=prompt)snapshot(-1);
        history=run.tokens;
        saved_rows=preview_rows;
        if(preview_rows){
            require(int(history.size())+preview_rows==preview_end,"stale marker preview");
            history.push_back(TurnMarkers::end);
            if(preview_rows==2)history.push_back(TurnMarkers::user);
            printf("marker rows=%d\n",preview_rows);
            preview_rows=0;
        }
    }
};
}
