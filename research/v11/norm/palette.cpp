// Independent lower bound against *any* global K-level reproduction alphabet.
// Include the integer log routine. Both solvers share the same object file.
#include "optimizer.cpp"
#include <cmath>
namespace pg_palette {
using namespace pg_norm;
constexpr int EXP=56,GRID=15;
constexpr I MASS=I(1)<<EXP, MESH=I(1)<<GRID;
constexpr i128 PHI=i128(L)*MESH, UNITY=PHI*MASS; // 2^119
struct Envelope{
    I log2=loghi(2);
    std::vector<i128> slope,offset;
    Envelope(){
        I prev=0;
        // g(x)=x * log(x) on [1,2], with upper endpoints.
        auto node=[&](I j)->I{
            if(j==MESH)return 0;
            if(j==2*MESH)return log2;
            return loghi(j)-GRID*loglo(2);
        };
        for(I j=MESH;j<2*MESH;j++){
            I a=node(j),b=node(j+1);
            I d=I(i128(j+1)*b-i128(j)*a);
            require(d>prev);prev=d;
            slope.push_back(i128(MESH)*d);
            offset.push_back(i128(j)*(a-d));
        }
        require(slope.back()<=slope[0]+i128(MESH)*log2);
    }
    i128 reward(I s,I m)const{
        // s positive sorted interval mass, m number of entries. Integer
        // secant majorant for m*(s/m)log(s/m), scaled by PHI.
        int e=63-__builtin_clzll(U(s/m));
        I j=(e>=GRID?s/(m<<(e-GRID)):(s<<(GRID-e))/m)-MESH;
        return s*(slope[j]+i128(e)*log2*MESH)+offset[j]*(m<<e);
    }
};
struct Trial{I price;int groups;i128 upper;};
struct Palette{
    int n,k;
    std::vector<I> sums;
    std::vector<i128> f;
    std::vector<int> count,queue,start;
    const Envelope& env;
    i128 reference=0;
    Palette(int n_,const I* w,int k_,const Envelope& tab):n(n_),k(k_),env(tab){
        require(n>=1&&n<=1048576&&k>=1&&k<=2048&&w);
        sums.assign(n+1,0);f.resize(n+1);count.resize(n+1);queue.resize(n+1);start.resize(n+1);
        for(int i=0;i<n;i++){
            require(w[i]>0&&w[i]<=MASS&&(i==0||w[i]>=w[i-1]));
            sums[i+1]=sums[i]+w[i];require(sums[i+1]<=MASS);
            reference+=i128(w[i])*loglo(w[i]);
        }
        require(sums[n]==MASS);
    }
    i128 score(int i,int j) const {
        return f[i]+env.reward(sums[j]-sums[i],j-i);
    }
    Trial run(I price){
        require(price>=0&&price<=MASS/8);
        i128 cost=i128(price)*PHI;
        int h=0,t=1;queue[0]=0;start[0]=1;f[0]=0;count[0]=0;
        for(int j=1;j<=n;j++){
            while(h+1<t&&start[h+1]<=j)h++;
            int winner=queue[h];
            f[j]=score(winner,j)-cost;count[j]=count[winner]+1;
            if(j==n)break;
            // For an increasing sequence, convex interval rewards are
            // anti-Monge. The new origin wins on a suffix, possibly empty.
            if(score(j,n)<score(queue[t-1],n))continue;
            int first=j+1;
            while(h<t){
                int back=queue[t-1],left=std::max(j+1,start[t-1]);
                if(score(j,left)>=score(back,left)){
                    --t;continue;
                }
                int right=n;
                while(right-left>1){
                    int mid=left+(right-left)/2;
                    if(score(j,mid)>=score(back,mid))right=mid;
                    else left=mid;
                }
                first=right;break;
            }
            queue[t]=j;start[t]=first;++t;
        }
        return {price,count[n],f[n]+cost*k};
    }
    // Slow, independent recurrence for checking the ordered queue on small inputs.
    Trial slow(I price){
        require(n<=4096&&price>=0&&price<=MASS/8);
        i128 cost=i128(price)*PHI;f[0]=0;count[0]=0;
        for(int j=1;j<=n;j++){
            int winner=0;
            for(int i=1;i<j;i++)if(score(i,j)>=score(winner,j))winner=i;
            f[j]=score(winner,j)-cost;count[j]=count[winner]+1;
        }
        return {price,count[n],f[n]+cost*k};
    }
    void solve(int maxiter,I forced,bool verify,I* info){
        require(maxiter>=1&&maxiter<=80&&info);
        Trial best{0,0,i128(1)<<126},left{},right{};
        I low=0,high=std::min(MASS/8,16*MASS/k);
        require(forced<=high);
        I p=forced>=0?forced:MASS/50000000;
        int passes=0;
        while(passes<maxiter){
            Trial a=run(p);++passes;
            if(verify){
                Trial b=slow(p);require(a.upper==b.upper&&a.groups==b.groups);
            }
            if(a.upper<best.upper)best=a;
            if(a.groups==k||forced>=0)break;
            if(a.groups>k){left=a;low=p;}
            else{right=a;high=p;}
            if(high-low<=1)break;
            if(left.groups&&right.groups){
                // Intersect the two active lines in the scalar price.
                i128 u=left.upper+i128(left.groups-k)*left.price*PHI;
                i128 v=right.upper+i128(right.groups-k)*right.price*PHI;
                p=I((u-v)/(i128(left.groups-right.groups)*PHI));
            }else{
                // Heuristic for the next query only. Each price certifies a
                // lower bound independently, regardless of how it was chosen.
                double step=double(a.groups)/k;
                p=I(p*std::clamp(step*step*step,.01,128.));
            }
            p=std::max(low+1,std::min(p,high-1));
        }
        i128 denom=i128(MESH)*MASS;
        i128 lb=reference*MESH-best.upper;
        info[0]=best.price;info[1]=best.groups;info[2]=passes;
        info[3]=I((lb-(lb<0?denom-1:0))/denom);
    }
};
static void transfer(int n,const double* p,const I* weights,const double* q,I* out){
    require(p&&q&&weights&&out&&n>0&&n<=1048576);
    I total=0,err=n;
    i128 val=0,sum=0;
    I l2=loghi(2),span=0;
    for(int i=0;i<n;i++){
        require(std::isfinite(p[i])&&p[i]>=0&&p[i]<=1&&weights[i]>=1&&weights[i]<=MASS);
        require(q[i]>0&&q[i]<=1&&std::isfinite(q[i]));
        total+=weights[i];require(total<=MASS);
        err+=std::abs(I(std::ldexp(p[i],EXP))-weights[i]);require(err<MASS/2);
        int e;double m=std::frexp(q[i],&e);
        I lo=loglo(I(std::ldexp(m,53)))+(e-53)*l2;
        span=std::max(span,-lo);
        val+=i128(weights[i])*(loghi(weights[i])-EXP*loglo(2)-lo);
        sum+=i128(std::ldexp(q[i],76))+1;
    }
    require(total==MASS&&sum>0);
    // Upper KL at w/2^56 against q/sum(q). ln x <= x-1.
    val+=(sum-(i128(1)<<76))*(i128(1)<<(EXP+48-76));
    out[0]=err;out[1]=I((val+MASS-1)/MASS);
    // Conservative continuity allowance for transferring to p/sum(p).
    out[2]=I((i128(err)*(55*L+span)+MASS-1)/MASS);
    out[3]=I((i128(err)*110*L+MASS-1)/MASS);
}
}
extern "C" int cache_oracle(int n,const std::int64_t* w,int k,int maxiter,
                            std::int64_t forced,int verify,std::int64_t* info){
    try{
        static const pg_palette::Envelope table;
        pg_palette::Palette solver(n,w,k,table);
        solver.solve(maxiter,forced,verify!=0,info);return 0;
    }catch(...){return 1;}
}
extern "C" int cache_transfer(int n,const double* p,const std::int64_t* w,
                              const double* q,std::int64_t* info){
    try{pg_palette::transfer(n,p,w,q,info);return 0;}
    catch(...){return 1;}
}
// A separate verifier may use these tentative potentials. It checks feasibility
// independently and therefore need not trust the optimizer or its queue.
extern "C" int cache_potential(int n,const std::int64_t* w,std::int64_t price,std::uint64_t* values){
    try{
        static const pg_palette::Envelope table;
        if(!values)return 1;
        pg_palette::Palette solver(n,w,1,table);
        solver.run(price);
        for(int j=0;j<=n;++j){
            pg_norm::u128 bits=pg_norm::u128(solver.f[j]);
            values[2*j]=std::uint64_t(bits);values[2*j+1]=std::uint64_t(bits>>64);
        }
        return 0;
    }catch(...){return 1;}
}
