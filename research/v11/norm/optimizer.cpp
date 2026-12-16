// Certified categorical approximation under one normalization and a fixed count.
// Python calls the C interface below. All ordering and pruning
// decisions use integers. Positive codebook entries and input masses are exact.
#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <cstring>
namespace pg_norm {
using i128=__int128;
using u128=unsigned __int128;
using I=std::int64_t;
using U=std::uint64_t;
using Code=std::uint16_t;
constexpr I W=I(1)<<52;                  // denominator of input masses
constexpr I L=I(1)<<48;                  // denominator of log brackets
constexpr i128 B=i128(1)<<100;           // W*L
constexpr i128 T=i128(1)<<78;            // s=S/T
constexpr i128 K=B/T;
constexpr I GUARD=16;
constexpr Code HIGH=0x8000;
inline void require(bool ok){if(!ok)throw std::runtime_error("precondition");}

// Return a nonnegative lower bound on ln(x)*2^48. Adding GUARD is an
// upper bound for every positive integer x < 2^127. No floating libm calls.
static I twice_atanh(U numerator,U denominator){
    constexpr int shift=60;
    U y=U((u128(numerator)<<shift)/denominator);
    U yy=U((u128(y)*y)>>shift);
    U v=y,total=0;
    for(int j=1;j<=39;j+=2){
        total+=v/U(j);
        v=U((u128(v)*yy)>>shift);
    }
    return I(2*total);
}
static I loglo(i128 x){
    require(x>0);
    static const I log2=twice_atanh(1,3);
    U high=U(u128(x)>>64);
    int k=high?127-__builtin_clzll(high):63-__builtin_clzll(U(x));
    U m=k<=60 ? U(x)<<(60-k) : U(u128(x)>>(k-60));
    constexpr U z=U(1)<<60;
    return I((i128(k)*log2+twice_atanh(m-z,m+z))>>12);
}
static I loghi(i128 x){return loglo(x)+GUARD;}
struct Grid{
    int count;
    const I* val;
    std::vector<I> log;
    Grid(const I* data,int size): count(size),val(data){
        require(data&&size>=1&&size<=16384);
        for(int i=0;i<size;i++){
            require(data[i]>=256&&data[i]<=(I(1)<<41));
            log.push_back(loghi(data[i]));
            if(i){
                require(data[i]>data[i-1]&&log[i]>log[i-1]);
                // Strictly decreasing secant slopes, even after rounding.
                if(i>1)require(i128(data[i]-data[i-1])*(log[i-1]-log[i-2])>
                               i128(data[i-1]-data[i-2])*(log[i]-log[i-1]));
            }
        }
    }
};
struct Edge{I s;i128 value;}; // lower approximation to concave part
struct Segment{Edge a,b;i128 lower;};
struct Later{bool operator()(const Segment& a,const Segment& b)const{
    if(a.lower!=b.lower)return a.lower>b.lower;
    return a.a.s>b.a.s;
}};
static i128 end_lower(const Edge& p){
    static const I Z=loglo(2);
    return p.value-B+i128(78*Z-loghi(p.s))*W;
}
// Floor/ceil of x*d/r without forming x*d in a fixed-width integer.
static i128 ratio(I x,i128 d,I r,bool ceil){
    return i128(x)*(d/r)+(i128(x)*(d%r)+(ceil?r-1:0))/r;
}
static Segment bound(const Edge& a,const Edge& b){
    I r=b.s-a.s;
    i128 d=b.value-a.value,lower;
    require(r>0&&d>0);
    if(ratio(a.s,d,r,false)>=B)lower=end_lower(a);
    else if(ratio(b.s,d,r,true)<=B)lower=end_lower(b);
    else{
        // Stationary S=(b.s-a.s)*B/d. Substitute in chord minus log S.
        static const I Z=loghi(2);
        lower=a.value-ratio(a.s,d,r,true)+i128(loglo(d)-loghi(r)-22*Z)*W;
    }
    return {a,b,lower};
}
struct Gain{
    i128 value;int index;
    bool operator<(const Gain& b)const{
        return value>b.value||(value==b.value&&index<b.index);
    }
};
struct Search{
    int n,k,mode;
    const I* w;
    Grid lo,hi;
    std::vector<I> prefix;
    std::vector<Code> x,y;
    std::vector<Gain> delta;
    I bestS=0;
    i128 best=i128(1)<<120;
    int calls=0;
    Search(int n_,int k_,int m,const I* w_,const I* low,int c1,const I* high,int c2)
      :n(n_),k(k_),mode(m),w(w_),lo(low,c1),hi(high,c2){
        require(n>=1&&n<=1048576&&k>=0&&k<=n&&mode>=0&&mode<=2);
        require(w&&((mode==0&&k==0)||mode>0));
        I s=0;prefix.resize(n+1);prefix[0]=0;
        for(int i=0;i<n;i++){
            require(w[i]>0&&w[i]<=W&&(!i||w[i-1]<=w[i]));
            s+=w[i];require(s<=W);prefix[i+1]=s;
        }
        require(s==W);
        x.resize(n);y.resize(n);delta.resize(n);
        require(std::max(low[0],high[0])<=1024*std::min(low[0],high[0]));
    }
    struct Totals{I scale=0;i128 log=0;};
    // At fixed S the best index increases with the input mass. Scan code
    // transitions. Prefix sums avoid visiting every token on a uniform run.
    void assign(const Grid& g,int left,int end,i128 s,Code* dest,Code flag,Totals& t){
        int start=left;
        for(int c=0;c<g.count&&start<end;c++){
            int stop=end;
            if(c+1<g.count){
                i128 cost=s*(g.val[c+1]-g.val[c]);
                I slope=g.log[c+1]-g.log[c];
                if(i128(w[end-1])*slope>cost){
                    if(i128(w[start])*slope>cost)continue;
                    int a=start,b=end-1;
                    while(b-a>1){
                        int m=(a+b)/2;
                        if(i128(w[m])*slope>cost)b=m;
                        else a=m;
                    }
                    stop=b;
                }
            }
            if(dest)std::fill(dest+start,dest+stop,Code(c)|flag);
            t.scale+=(stop-start)*g.val[c];
            t.log+=i128(prefix[stop]-prefix[start])*g.log[c];
            start=stop;
        }
        require(start==end);
    }
    Edge probe(I S,Code* dst=nullptr){
        i128 s=i128(S)*K;
        Totals a;
        if(mode<2||k==0||k==n){
            assign(lo,0,n-k,s,dst,0,a);assign(hi,n-k,n,s,dst,HIGH,a);
        }else{
            Totals b;
            assign(lo,0,n,s,x.data(),0,a);assign(hi,0,n,s,y.data(),0,b);
            for(int i=0;i<n;i++){
                i128 gain=s*(lo.val[x[i]]-hi.val[y[i]])+i128(w[i])*(hi.log[y[i]]-lo.log[x[i]]);
                delta[i]={gain,i};
            }
            std::nth_element(delta.begin(),delta.begin()+k,delta.end());
            if(dst)std::copy(x.begin(),x.end(),dst);
            for(int z=0;z<k;z++){
                int i=delta[z].index;
                a.scale+=hi.val[y[i]]-lo.val[x[i]];
                a.log+=i128(w[i])*(hi.log[y[i]]-lo.log[x[i]]);
                if(dst)dst[i]=y[i]|HIGH;
            }
        }
        require(a.scale>0);
        // log[] is rounded up. It can lower the objective by at most GUARD/L.
        i128 upper=i128(loghi(a.scale)+GUARD)*W-a.log;
        if(upper<best){best=upper;bestS=S;}
        calls++;
        return {S,s*a.scale-a.log};
    }
    void solve(int exponent,int limit,Code* out,I* info){
        require(out&&info&&exponent>=4&&exponent<=45&&limit>=80&&limit<=1000000);
        i128 denominator=i128(n)*std::min(lo.val[0],hi.val[0]);
        i128 num=i128(n)*std::max(lo.val[lo.count-1],hi.val[hi.count-1]);
        const i128 cap=(T+denominator-1)/denominator;
        require(cap<(i128(1)<<63));
        I left=I(T/num),right=I(cap);
        require(0<left&&left<right);
        std::priority_queue<Segment,std::vector<Segment>,Later> queue;
        Edge p=probe(left);
        while(p.s<right){
            Edge q=probe(p.s<=right/2?p.s*2:right);
            queue.push(bound(p,q));p=q;
        }
        const i128 tol=B>>exponent;
        while(calls<limit&&best-queue.top().lower>tol){
            auto span=queue.top();
            if(span.b.s-span.a.s<=1)break;
            queue.pop();
            Edge c=probe(span.a.s+(span.b.s-span.a.s)/2);
            queue.push(bound(span.a,c));queue.push(bound(c,span.b));
        }
        i128 lower=queue.top().lower;
        require(bestS>0&&best>=lower);
        int used=calls;
        I chosen=bestS;
        probe(chosen,out);
        require(bestS==chosen);
        // Return conservative bounds in 2^-48 nats, floor toward -infinity.
        info[0]=used;
        info[1]=chosen;
        info[2]=I((lower-(lower<0?W-1:0))/W);
        info[3]=I((best+W-1)/W);
        info[4]=I(best-lower<=tol);
        info[5]=I(queue.size());
    }
};
}
extern "C" int cache_optimize(int n,int k,int mode,const std::int64_t* w,
     const std::int64_t* low,int c1,const std::int64_t* high,int c2,
     int exponent,int limit,std::uint16_t* codes,std::int64_t* info){
    try{pg_norm::Search solver(n,k,mode,w,low,c1,high,c2);solver.solve(exponent,limit,codes,info);return 0;}
    catch(...){return 1;}
}
extern "C" std::int64_t cache_log_lower(std::uint64_t high,std::uint64_t low){
    using namespace pg_norm;
    u128 v=(u128(high)<<64)|low;
    if(!v||high>>63)return -1;
    return loglo(i128(v));
}

