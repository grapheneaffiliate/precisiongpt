#include <cmath>
// Exact per-output-row optimization for a fixed menu of pairs.
// The input is a quantized quadratic: integral symmetric H, integral G and
// exact signed differences in units of 2^-24, the binary16 quantum.
// Only 64 entries are accumulated before widening to signed 128-bit.
// Neither branch elimination nor comparisons use floating point.
#include <cstdint>
#include <algorithm>
#include <array>
#include <limits>
#include <cstring>
#include <omp.h>
#include <immintrin.h>
namespace solve {
using I=__int128_t;
using U=__uint128_t;
constexpr int MAX=48;
constexpr I INF=I(1)<<119;
using Labels=std::array<unsigned char,MAX>;
inline int first(int x){return __builtin_ctz(unsigned(x));}
inline bool single(int x){return !(x&(x-1));}
inline I absolute(I n){return n>=0?n:-n;}
static inline int64_t dot64(const int32_t* h,const int32_t* d){
#if defined(__AVX512F__)
    auto r=_mm512_setzero_si512();
    for(int i=0;i<64;i+=16){
        auto x=_mm512_loadu_si512(h+i),y=_mm512_loadu_si512(d+i);
        r=_mm512_add_epi64(r,_mm512_mul_epi32(x,y));
        r=_mm512_add_epi64(r,_mm512_mul_epi32(_mm512_srli_epi64(x,32),_mm512_srli_epi64(y,32)));
    }
    return _mm512_reduce_add_epi64(r);
#else
    int64_t s=0;
    #pragma omp simd reduction(+:s)
    for(int i=0;i<64;i++)s+=int64_t(h[i])*int64_t(d[i]);
    return s;
#endif
}
struct Solver {
    I u[MAX][3],norm[MAX][3][3],e[MAX][MAX][3][3];
    I best=0;
    Labels picks{},greedy{};
    int n;
    int64_t tries=0,success=0;
    int64_t nodes=0,limit=0,prunes=0,removed=0;
    int root_unfixed=-1,root_live=-1;
    bool failure=false;
    explicit Solver(int dim,int64_t max_nodes):n(dim),limit(max_nodes){
        // Edge and unary terms of state 0 are exactly zero.
        for(int i=0;i<n;i++){u[i][0]=0;
            for(int j=0;j<n;j++)for(int a=0;a<3;a++)e[i][j][0][a]=e[i][j][a][0]=0;}
    }
    void setup(int k,const int32_t* H,const int64_t* G,const int32_t* d,int stride){
        // H entries <= 2^26, differences <= 2^29. Therefore every 64-term
        // inner product has magnitude <= 2^61, an edge <= 2^97 and the total
        // and all doubled lower bounds fit below 2^113 even with 48 pairs.
        for(int i=0;i<n;i++){
            for(int j=0;j<=i;j++){
                I vals[2][2]={{0,0},{0,0}};
                const int32_t* d0=d+64*j;
                for(int h=0;h<64;h++){
                    const int32_t* p=H+(64*i+h)*k+64*j;
                    auto x=dot64(p,d0),y=dot64(p,d0+stride);
                    int64_t v=d[64*i+h],w=d[stride+64*i+h];
                    vals[0][0]+=I(v)*x;vals[1][1]+=I(w)*y;
                    vals[0][1]+=I(v)*y;vals[1][0]+=I(w)*x;
                }
                if(i==j){
                    norm[i][0][1]=norm[i][1][0]=2*absolute(vals[0][0]);
                    norm[i][0][2]=norm[i][2][0]=2*absolute(vals[1][1]);
                    norm[i][1][2]=norm[i][2][1]=2*absolute(vals[0][0]+vals[1][1]-vals[0][1]-vals[1][0]);
                    for(int a=0;a<2;a++){
                        I t=vals[a][a];
                        for(int h=0;h<64;h++)t+=2*I(G[64*i+h])*d[stride*a+64*i+h];
                        u[i][a+1]=t;
                    }
                }else{
                    for(int a=0;a<2;a++)for(int b=0;b<2;b++)
                        e[i][j][a+1][b+1]=e[j][i][b+1][a+1]=2*vals[a][b];
                }
            }
        }
    }
    I eval(const Labels& a)const{
        I val=0;
        for(int i=0;i<n;i++){
            val+=u[i][a[i]];
            for(int j=0;j<i;j++)val+=e[i][j][a[i]][a[j]];
        }
        return val;
    }
    // Exact for a single substitution at i under any completion of the other domains.
    // If a can always be replaced by b, eliminate it. Ties always retain a representative.
    void filter(Labels& domain){
        bool more=true;
        while(more){
            more=false;
            for(int i=0;i<n;i++){
                if(single(domain[i]))continue;
                for(int a=0;a<3;a++)if(domain[i]&(1<<a)){
                    if(single(domain[i]))break;
                    for(int b=0;b<3;b++)if(a!=b&&(domain[i]&(1<<b))){
                        I gap=u[i][a]-u[i][b];
                        for(int j=0;j<n;j++)if(j!=i){
                            int m=domain[j];
                            I r=(m&1)?0:INF;
                            if(m&2)r=std::min(r,e[i][j][a][1]-e[i][j][b][1]);
                            if(m&4)r=std::min(r,e[i][j][a][2]-e[i][j][b][2]);
                            gap+=r;
                        }
                        if(gap>0||(gap==0&&b<a)){
                            domain[i]&=~(1<<a);more=true;++removed;break;
                        }
                    }
                }
            }
        }
    }
    void descend(Labels a){
        for(int pass=0;pass<12;pass++){
            bool again=false;
            for(int i=0;i<n;i++){
                I cost[3]={0,u[i][1],u[i][2]};
                for(int j=0;j<n;j++)if(j!=i){
                    for(int b=1;b<3;b++)cost[b]+=e[i][j][b][a[j]];
                }
                int c=int(std::min_element(cost,cost+3)-cost);
                if(a[i]!=c){again=true;a[i]=c;}
            }
            if(!again)break;
        }
        const I y=eval(a);
        if(y<best){picks=a;best=y;}
    }
#include "factor.inc"
    void search(Labels mask){
        if(failure)return;
        if(++nodes>limit){failure=true;return;}
        filter(mask);
        if(nodes==1){
            root_unfixed=root_live=0;
            for(int i=0;i<n;i++){root_unfixed+=!single(mask[i]);root_live+=__builtin_popcount(unsigned(mask[i]));}
        }
        // Split each pair interaction equally between its endpoints.
        // Each local minimization may choose the neighbor independently.
        I lower=0,widest=-1;
        int branch=-1;
        Labels proposal{};
        for(int i=0;i<n;i++){
            I low=INF,high=-INF;
            for(int a=0;a<3;a++)if(mask[i]&(1<<a)){
                I value=2*u[i][a];
                if(a!=0)for(int j=0;j<n;j++)if(j!=i){
                    int m=mask[j];I r=(m&1)?0:INF;
                    if(m&2)r=std::min(r,e[i][j][a][1]);
                    if(m&4)r=std::min(r,e[i][j][a][2]);
                    value+=r;
                }
                if(value<low){proposal[i]=a;low=value;}
                high=std::max(high,value);
            }
            lower+=low;
            if(!single(mask[i])&&high-low>widest){widest=high-low;branch=i;}
        }
        I actual=eval(proposal);
        if(lower>2*actual){failure=true;return;}
        if(actual<best){best=actual;picks=proposal;}
        if(lower>=2*best){++prunes;return;}
        if(branch<0){failure=true;return;}
        int suggestion=-1;
        if(factored(mask,suggestion)){++prunes;return;}
        if(suggestion>=0&&!single(mask[suggestion]))branch=suggestion;
        // Split on the suggested branch or largest unequal bounds, incumbent first.
        int a=picks[branch];
        for(int iteration=0;iteration<3;iteration++){
            int b=(a+iteration)%3;
            if(mask[branch]&(1<<b)){Labels sub=mask;sub[branch]=1<<b;search(sub);}
        }
    }
    void optimize(){
        for(int i=0;i<n;i++)greedy[i]=int(std::min_element(u[i],u[i]+3)-u[i]);
        descend(greedy);descend(Labels{});
        Labels all;all.fill(7);search(all);
        if(eval(picks)!=best||best>0||best>eval(greedy))failure=true;
    }
    void output(uint8_t* opt,uint8_t* simple,int64_t* report,uint64_t* values){
        std::copy(picks.begin(),picks.begin()+n,opt);
        std::copy(greedy.begin(),greedy.begin()+n,simple);
        report[0]=nodes;report[1]=prunes;report[2]=removed;report[3]=root_unfixed;report[4]=root_live;
        report[5]=failure;report[6]=tries;report[7]=success;
        I local=0;for(int i=0;i<n;i++)local+=u[i][greedy[i]];
        I scores[3]={best,eval(greedy),local};
        for(int i=0;i<3;i++){
            values[2*i]=uint64_t(U(scores[i]));values[2*i+1]=uint64_t(U(scores[i])>>64);
        }
    }
};
}
extern "C" int solve_exact(int m,int k,int nt,int64_t maxn,const int32_t* H,const int64_t* G,
             const int32_t*d,uint8_t*y,uint8_t*simple,int64_t*stats,uint64_t*values){
    using namespace solve;
    if(m<1||k<64||k>3072||k%64||nt<1||maxn<1||int64_t(m)*k>100000000)return -1;
    for(int i=0;i<k;i++)for(int j=0;j<k;j++)
        if(H[i*k+j]!=H[j*k+i]||absolute(I(H[i*k+j]))>(I(1)<<26))return -2;
    for(int i=0;i<2*m*k;i++)if(absolute(I(d[i]))>(I(1)<<29))return -3;
    for(int i=0;i<m*k;i++)if(absolute(I(G[i]))>(I(1)<<61))return -4;
    int failed=0;
    #pragma omp parallel for num_threads(nt) reduction(+:failed) schedule(dynamic,8)
    for(int i=0;i<m;i++){
        Solver s(k/64,maxn);
        s.setup(k,H,G+i*k,d+i*k,m*k);
        s.optimize();
        s.output(y+i*(k/64),simple+i*(k/64),stats+8*i,values+6*i);
        failed+=s.failure;
    }
    return failed;
}

