#pragma once
#include "bpe.hpp"
#include "pairkern.hpp"
#include "rowheader.hpp"
#include "packed.hpp"
#include <ggml.h>
#include <ggml-cpu.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <cmath>
#include <memory>
#include <cstring>
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#ifdef __AVX2__
#include <immintrin.h>
#endif
namespace precision {
using Vec=std::vector<float>;
using Raw=std::vector<uint8_t>;
constexpr int dim=768,vocab=50257,ctx=1024,layers=12;
inline float dot(const float* x,const float*y,int n) {
    float sum=0;
    int i=0;
#ifdef __AVX2__
    auto acc=_mm256_setzero_ps();
    for(;i+8<=n;i+=8){
        auto u=_mm256_loadu_ps(x+i),v=_mm256_loadu_ps(y+i);
        acc=_mm256_fmadd_ps(u,v,acc);
    }
    auto a=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
    auto b=_mm_add_ps(a,_mm_movehl_ps(a,a));sum=_mm_cvtss_f32(_mm_add_ss(b,_mm_shuffle_ps(b,b,1)));
#endif
    for(;i<n;++i)sum+=x[i]*y[i];
    return sum;
}
class Team {
    std::mutex lock;
    std::condition_variable go,done;
    std::vector<std::thread> workers;
    std::function<void(int,int)> body;
    int jobs=0,active=0,nthreads=1;
    uint64_t epoch=0;
    bool stopping=false;
    void execute(int index){
        int l=jobs*index/nthreads,h=jobs*(index+1)/nthreads;
        if(l<h)body(l,h);
    }
    void worker(int id){
        std::unique_lock<std::mutex> lk(lock);
        uint64_t prev=0;
        for(;;){
            go.wait(lk,[&]{return stopping||epoch!=prev;});
            if(stopping)break;
            prev=epoch;
            lk.unlock();
            execute(id);
            lk.lock();
            if(!--active)done.notify_one();
        }
    }
    void stop(){
        {std::lock_guard<std::mutex> lk(lock);stopping=true;}
        go.notify_all();
        for(auto& w:workers)if(w.joinable())w.join();
    }
public:
    explicit Team(int n):nthreads(n){
        need(n>=1 && n<=64,"Thread count outside 1 through 64");
        try{for(int i=1;i<n;i++)workers.emplace_back([this,i]{worker(i);});}
        catch(...){stop();throw;}
    }
    ~Team(){stop();}
    Team(const Team&)=delete;
    Team& operator=(const Team&)=delete;
    template<class Function>void run(int n,Function fn) {
        if(nthreads==1||n<nthreads*3){fn(0,n);return;}
        {std::lock_guard<std::mutex> lk(lock);jobs=n;body=std::move(fn);active=nthreads-1;++epoch;}
        go.notify_all();execute(0);
        std::unique_lock<std::mutex> lk(lock);
        done.wait(lk,[&]{return !active;});
        body={};
    }
};
inline ggml_type format(int id) {
    switch(id){
        case 0:return GGML_TYPE_F32;
        case 3:return GGML_TYPE_Q3_K;
        case 4:return GGML_TYPE_Q4_0;
        case 35:case 36:case 37:case 38:return GGML_TYPE_Q4_0; // stride only. The tagged decoder is mandatory.
        case 5:return GGML_TYPE_Q5_0;
        case 6:return GGML_TYPE_Q6_K;
        case 8:return GGML_TYPE_Q8_0;
        case 14:return GGML_TYPE_Q4_K;
        case 15:return GGML_TYPE_Q5_K;
        default:throw std::runtime_error("Format unavailable");
    }
}
struct Matrix {
    int m=0,k=0;
    ggml_type type=GGML_TYPE_F32;
    size_t stride=0;
    Vec full;
    Raw packed;
    int codec=0;
    std::vector<uint8_t> usesK;
    void read(std::istream&f,int rows,int cols,ggml_type tt,uint64_t n,int tagged) {
        codec=tagged;
        m=rows;k=cols;type=tt;
        if(type==GGML_TYPE_F32){
            need(n==uint64_t(rows)*std::max(1,cols)*4,"Invalid FP32 length");
            full.resize(n/4);read_exact(f,full.data(),n);
        }else{
            const auto* tr=ggml_get_type_traits_cpu(type);
            need(cols>0 && cols%ggml_blck_size(type)==0 && tr && tr->vec_dot &&
                 ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float &&
                 ggml_get_type_traits(type)->to_float,"Kernel unavailable");
            stride=ggml_row_size(type,k);
            need(n==stride*rows,"Invalid packed length");
            packed.resize(n);read_exact(f,packed.data(),n);
            if(codec==38){
                need(k%32==0 && stride==size_t(k/32)*18,"Invalid masked stride");
                for(size_t h=0;h<n;h+=18)need(packed[h]!=0,"Invalid masked scale");
            }
            if(codec==35)need(k%64==0 && type==GGML_TYPE_Q4_0 && pairq::valid(packed.data(),n),
                           "Invalid paired scale encoding");
            if(codec==36)need(k%64==0 && levelq::valid(packed.data(),n),
                             "Invalid alphabet scale encoding");
            if(codec==37){
                need(k>=768&&k%256==0&&stride==ggml_row_size(GGML_TYPE_Q4_K,k),"Invalid row width");
                usesK.resize(rows);
                for(int j=0;j<rows;j++){
                    auto *p=packed.data()+size_t(j)*stride;
                    usesK[j]=(levelq::bits16(p)&0x7fff)==0x7fff;
                    if(usesK[j]){
                        need(rowheader::restore(p),"Invalid Q4_K prefix");
                        for(size_t q=0;q<stride;q+=144)
                            need(!levelq::escape(levelq::bits16(p+q))&&!levelq::escape(levelq::bits16(p+q+2)),
                                 "Invalid Q4_K multiplier");
                    }else need(levelq::valid(p,stride),"Invalid nonuniform row");
                }
            }
        }
    }
    void row(int j,float*out)const{
        need(codec<35&&0<=j&&j<m&&k>0,"Embedding row out of bounds");
        if(type==GGML_TYPE_F32)std::copy_n(full.data()+size_t(j)*k,k,out);
        else ggml_get_type_traits(type)->to_float(packed.data()+j*stride,out,k);
    }
    void project(Team&team,const Vec& x,Vec& out,int count,const float*bias=nullptr)const{
        need(m>0&&k>0&&count>0&&size_t(count)*k==x.size(),"Invalid projection");
        out.resize(size_t(m)*count);
        if(type==GGML_TYPE_F32){
            team.run(m,[&](int l,int h){for(int j=l;j<h;j++)for(int i=0;i<count;i++)
                out[i*m+j]=dot(full.data()+size_t(j)*k,x.data()+i*k,k)+(bias?bias[j]:0.f);});
            return;
        }
        if(codec==38){
            const auto a=levelq::activate(x.data(),count,k);
            team.run(m,[&](int l,int h){
                for(int j=l;j<h;j++){
                    const auto ptr=packed.data()+size_t(j)*stride;
                    masked::row(ptr,a.data(),count,m,k,bias?bias[j]:0.f,out.data()+j);
                }
            });
            return;
        }
        if(codec==36||codec==37){
            const auto a=levelq::activate(x.data(),count,k);
            const auto tr=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
            const auto act=ggml_get_type_traits_cpu(tr->vec_dot_type);
            const auto r=ggml_row_size(tr->vec_dot_type,k);
            Raw tmp;
            if(codec==37){
                tmp.resize(size_t(count)*r);
                for(int i=0;i<count;i++)act->from_float(x.data()+size_t(i)*k,tmp.data()+size_t(i)*r,k);
            }
            team.run(m,[&](int l,int h){
                for(int j=l;j<h;j++){
                    auto p=packed.data()+size_t(j)*stride;
                    const float c=bias?bias[j]:0.f;
                    if(codec==37&&usesK[j]){
                        for(int i=0;i<count;i++){
                            float value;
                            tr->vec_dot(k,&value,0,p,0,tmp.data()+size_t(i)*r,0,1);
                            out[size_t(i)*m+j]=value+c;
                        }
                    }else levelq::row(p,a.data(),count,m,k,c,out.data()+j);
                }
            });
            return;
        }
        if(codec==35 || (type==GGML_TYPE_Q4_0&&k%64==0&&m!=vocab)){
            const auto a=pairq::activate(x.data(),count,k);
            team.run(m,[&](int l,int h){
                for(int j=l;j<h;j++)
                    pairq::row(packed.data()+size_t(j)*stride,a.data(),count,m,k,
                               bias?bias[j]:0.f,out.data()+j);
            });
            return;
        }
        const auto tr=ggml_get_type_traits_cpu(type);
        const auto act=ggml_get_type_traits_cpu(tr->vec_dot_type);
        const auto r=ggml_row_size(tr->vec_dot_type,k);
        Raw tmp(size_t(count)*r);
        for(int i=0;i<count;i++)act->from_float(x.data()+i*k,tmp.data()+i*r,k);
        team.run(m,[&](int l,int h){
            for(int j=l;j<h;j++){
                const void *wi=packed.data()+size_t(j)*stride;
                for(int i=0;i<count;i++){
                    float val;
                    tr->vec_dot(k,&val,0,wi,0,tmp.data()+size_t(i)*r,0,1);
                    out[i*m+j]=val+(bias?bias[j]:0.f);
                }
            }
        });
    }
};

struct Model {
    std::unordered_map<std::string,Matrix> map;
    Vec A,B,D,mu;
    int rank=0;
    bool post=false;
    struct Cache {Vec k,v;};
    std::array<Cache,layers> cache;
    int pos=0;
    Team team;
    explicit Model(const std::filesystem::path& path,int threads):team(threads){
        ggml_cpu_init();
        std::ifstream f(path,std::ios::binary);
        need(bool(f),"Could not open model "+path.u8string());
        std::string magic=bytes(f,8);
        auto n=scalar<uint32_t>(f),version=scalar<uint32_t>(f);
        need(n==148&&((magic=="G2TBL002"&&version==2)||(magic=="GPT2CPU1"&&version==1)),"Unsupported model file");
        bytes(f,48);
        std::unordered_map<std::string,std::pair<int,int>> shape;
        shape["wte.weight"]={vocab,dim};shape["wpe.weight"]={ctx,dim};
        for(auto suffix:{"weight","bias"})shape[std::string("ln_f.")+suffix]={dim,0};
        std::array<std::string,4> names={"attn.c_attn","attn.c_proj","mlp.c_fc","mlp.c_proj"};
        int rows[4]={2304,dim,3072,dim},cols[4]={dim,dim,dim,3072};
        for(int j=0;j<layers;j++){
            const auto head="h."+std::to_string(j)+".";
            for(auto p:{"ln_1.","ln_2."})for(auto s:{"weight","bias"}) shape[head+p+s]={dim,0};
            for(int q=0;q<4;++q){
                shape[head+names[q]+".weight"]={rows[q],cols[q]};
                shape[head+names[q]+".bias"]={rows[q],0};
            }
        }
        for(uint32_t j=0;j<n;j++){
            std::string name=bytes(f,40);
            const auto cut=name.find('\0');if(cut!=std::string::npos)name.resize(cut);
            auto b=scalar<uint32_t>(f),m=scalar<uint32_t>(f),k=scalar<uint32_t>(f),flags=scalar<uint32_t>(f);
            auto length=scalar<uint64_t>(f);
            auto expected=shape.find(name);
            need(expected!=shape.end()&&expected->second.first==int(m)&&expected->second.second==int(k)&&flags==0,"Bad tensor header");
            need(b==0||(k>0&&name!="wpe.weight"),"Auxiliary tensor must be FP32");
            need(b<35||name.rfind("h.",0)==0,"Paired format is restricted to projections");
            map[name].read(f,int(m),int(k),format(b),length,int(b));
            bytes(f,(64-length%64)%64);shape.erase(expected);
        }
        need(shape.empty(),"Missing tensors");
        if(version==2){
            need(bytes(f,8)=="TIEDPROJ","Missing table factors");
            auto r=scalar<uint32_t>(f),same=scalar<uint32_t>(f),after=scalar<uint32_t>(f),sv=scalar<uint32_t>(f);
            need(r<=dim&&same<=1&&after<=1&&sv==1,"Unsupported correction");
            bytes(f,40);rank=int(r);post=after!=0;
            auto read=[&](Vec&v,int size){v.resize(size);read_exact(f,v.data(),4ull*size);};
            read(mu,dim);read(A,dim*rank);
            if(same)B=A;else read(B,dim*rank);
            read(D,vocab*rank);
            bytes(f,(64-(uint64_t(f.tellg())%64))%64);
        }
        need(f.peek()==EOF,"Trailing model data");
    }
    const Matrix& get(const std::string& k)const{return map.at(k);}
    void reset(){pos=0;for(auto& c:cache){c.k.clear();c.v.clear();}}
    static Vec trans(const float*x,const Vec&m,int r){
        Vec z(r,0.f);
        for(int i=0;i<dim;i++)for(int j=0;j<r;j++)z[j]+=x[i]*m[i*r+j];
        return z;
    }
    void embed(int tok,float* out)const{
        get("wte.weight").row(tok,out);
        if(rank){
            Vec c=post?Vec(rank,0.f):trans(out,A,rank);
            for(int j=0;j<rank;j++)c[j]=D[tok*rank+j]-c[j];
            for(int i=0;i<dim;i++)out[i]+=dot(B.data()+i*rank,c.data(),rank);
        }
        if(!mu.empty())for(int i=0;i<dim;i++)out[i]+=mu[i];
    }
    Vec logits(Vec h){
        Vec v,coef;
        if(rank){
            coef=trans(h.data(),B,rank);
            if(!post)for(int i=0;i<dim;i++)h[i]-=dot(A.data()+i*rank,coef.data(),rank);
        }
        get("wte.weight").project(team,h,v,1);
        if(rank)team.run(vocab,[&](int l,int u){
            for(int j=l;j<u;j++)v[j]+=dot(D.data()+j*rank,coef.data(),rank);
        });
        return v;
    }
    void norm(const Vec&x,const std::string&prefix,Vec& y)const{
        const auto&g=get(prefix+".weight").full;
        const auto&b=get(prefix+".bias").full;
        y.resize(x.size());
        for(size_t j=0;j<x.size();j+=dim){
            double sum=0,v=0;
            for(int i=0;i<dim;i++)sum+=x[j+i];
            float mean=float(sum/dim);
            for(int i=0;i<dim;i++){double a=x[j+i]-mean;v+=a*a;}
            float inv=1.f/std::sqrt(float(v/dim)+1e-5f);
            for(int i=0;i<dim;i++)y[j+i]=(x[j+i]-mean)*inv*g[i]+b[i];
        }
    }

    Vec forward(const std::vector<int>& tokens) {
        need(!tokens.empty() && tokens.size()<=size_t(ctx-pos),"Context too long or empty");
        const int n=int(tokens.size());
        Vec x(n*dim),s,qkv,attn(n*dim),y,z;
        const auto& wpe=get("wpe.weight").full;
        for(int t=0;t<n;++t){
            embed(tokens[t],x.data()+t*dim);
            for(int j=0;j<dim;j++)x[t*dim+j]+=wpe[(pos+t)*dim+j];
        }
        for(int l=0;l<layers;++l){
            const std::string p="h."+std::to_string(l)+".";
            auto project=[&](const std::string& k,const Vec& src,Vec& dest){
                get(p+k+".weight").project(team,src,dest,n,get(p+k+".bias").full.data());
            };
            norm(x,p+"ln_1",s);
            project("attn.c_attn",s,qkv);
            auto& c=cache[l];
            c.k.resize((pos+n)*dim);
            c.v.resize((pos+n)*dim);
            for(int t=0;t<n;t++){
                std::copy_n(qkv.data()+dim*(3*t+1),dim,c.k.data()+(pos+t)*dim);
                std::copy_n(qkv.data()+dim*(3*t+2),dim,c.v.data()+(pos+t)*dim);
            }
            team.run(n*12,[&](int lo,int hi){
                float weights[ctx];
                for(int j=lo;j<hi;++j){
                    const int t=j/12,offset=(j%12)*64,last=pos+t;
                    const float *q=qkv.data()+3*t*dim+offset;
                    float high=-std::numeric_limits<float>::infinity();
                    for(int a=0;a<=last;a++){
                        weights[a]=dot(q,c.k.data()+a*dim+offset,64)*0.125f;
                        high=std::max(high,weights[a]);
                    }
                    float total=0;
                    for(int a=0;a<=last;a++)total+=(weights[a]=std::exp(weights[a]-high));
                    float* y0=attn.data()+j*64;
                    std::fill_n(y0,64,0.f);
                    for(int a=0;a<=last;++a){
                        const float w=weights[a]/total;
                        const float* v=c.v.data()+a*dim+offset;
                        for(int d=0;d<64;d++)y0[d]+=v[d]*w;
                    }
                }
            });
            project("attn.c_proj",attn,y);
            for(size_t i=0;i<x.size();i++) x[i]+=y[i];
            norm(x,p+"ln_2",s);
            project("mlp.c_fc",s,z);
            for(float &v:z)v=0.5f*v*(1.f+std::tanh(.7978845608028654f*(v+.044715f*(v*v*v))));
            project("mlp.c_proj",z,y);
            for(size_t i=0;i<x.size();i++)x[i]+=y[i];
        }
        pos+=n;
        Vec last(x.end()-dim,x.end());
        norm(last,"ln_f",s);
        auto out=logits(std::move(s));
        for(float val:out)if(!std::isfinite(val))throw std::runtime_error("Non-finite logits");
        return out;
    }
};
} // namespace precision

