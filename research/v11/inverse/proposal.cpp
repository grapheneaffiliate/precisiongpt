// Untrusted floating-point proposal for a minimum table-size proof.
// A second program reconstructs the prices and verifies every comparison.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using real=long double;
struct Sweep {
    int n;
    std::vector<real> sums,f;
    std::vector<int> winners,count,start,pred;
    real entropy;
    Sweep(int n_,const double* p):n(n_),sums(n+1),f(n+1),winners(n+1),
                     count(n+1),start(n+1),pred(n+1),entropy(0){
        real carry=0,ce=0;
        for(int j=0;j<n;j++){
            real x=p[j],term=x-carry;
            sums[j+1]=sums[j]+term;
            carry=(sums[j+1]-sums[j])-term;
            term=x*std::log(x)-ce;
            real nsum=entropy+term;
            ce=(nsum-entropy)-term;
            entropy=nsum;
        }
    }
    real value(int i,int j)const{
        real s=sums[j]-sums[i];
        return f[i]+s*std::log(s/(j-i));
    }
    void run(real fee){
        int h=0,t=1;
        start[h]=1;winners[h]=0;
        for(int j=1;j<=n;j++){
            while(h+1<t&&start[h+1]<=j)h++;
            int a=winners[h];
            pred[j]=a;
            f[j]=value(a,j)-fee;
            count[j]=count[a]+1;
            if(j==n)break;
            if(value(j,n)<value(winners[t-1],n))continue;
            int begin=j+1;
            while(h<t){
                int b=winners[t-1],l=std::max(j+1,start[t-1]),r=n;
                if(value(j,l)>=value(b,l)){t--;continue;}
                while(r-l>1){
                    int m=(l+r)/2;
                    if(value(j,m)<value(b,m))l=m;else r=m;
                }
                begin=r;break;
            }
            start[t]=begin;winners[t++]=j;
        }
    }
};
}
// p is ascending with its original binary64 sum. Work in raw mass units.
extern "C" int inverse_path(int n,const double* p,double loss,double start,
                     std::int32_t* length,double* result){
    if(!p||!length||!result||n<2||n>(1<<20)||loss<=0||start<=0)return -1;
    for(int j=0;j<n;j++)
        if(p[j]<=0||!std::isfinite(p[j])||(j&&p[j]<p[j-1]))return -1;
    Sweep dp(n,p);
    real target=dp.sums[n]*loss;
    real low=0,high=0,dlo=0,dhi=0;
    int klo=0,khi=0;
    double price=start;
    int best=n+1,at=0;
    real ratio=0;
    for(int iter=1;iter<=48;iter++){
        dp.run(price);
        int k=dp.count[n];
        real d=dp.entropy-dp.f[n]-real(price)*k;
        real r=1-(target-d)/price;
        if(d<=target && (k<best || (k==best && r>ratio))){
            best=k;ratio=r;at=iter;
            for(int j=1;j<=n;j++)length[j-1]=j-dp.pred[j];
            result[0]=price;result[1]=double(r);result[2]=double(d);
            result[3]=at;
            if(r>1.e-7L)return best;
        }
        if(d<=target){
            low=price;dlo=d;klo=k;
        }else{
            high=price;dhi=d;khi=k;
        }
        if(high>0&&low>0){
            if(klo<=khi)break;
            real candidate=(dhi-dlo)/(klo-khi);
            if(!(low<candidate&&candidate<high))candidate=(low+high)*0.5L;
            price=double(candidate);
        }else{
            real ratio1=std::pow(target/std::max(d,target*0.01L),1.35L);
            if(high==0)ratio1=std::clamp(ratio1,1.0005L,12.L);
            else ratio1=std::clamp(ratio1,0.08L,0.9995L);
            price*=double(ratio1);
        }
        if(!std::isfinite(price)||!(low<price&&(high<=0||price<high)))break;
    }
    return best<=n?best:-2;
}
