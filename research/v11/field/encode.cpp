// Offline encoder. For a fixed scale and separable quadratic weights,
// every mask is evaluated by four Walsh-Hadamard transforms. The full
// covariance search below is heuristic. It rechecks actual losses.
#include "patterns.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include <omp.h>
using namespace masked;
namespace {
constexpr int N=32,Top=10;
constexpr double inf=std::numeric_limits<double>::infinity();
template<int J> inline void transform(double* x){
    for(int i=0;i<N;i+=2*J){
        #pragma omp simd
        for(int k=0;k<J;k++){
            const double a=x[i+k],b=x[i+k+J];
            x[i+k]=a+b;x[i+k+J]=a-b;
        }
    }
}
inline void walsh(double* x){
    transform<1>(x);transform<2>(x);transform<4>(x);
    transform<8>(x);transform<16>(x);
}
inline int pick(double scaled,int offset){
    const double z=std::min(15.,std::max(0.,(scaled-double(offset)+2.)*.25));
    return int(z);
}
struct Option{double loss;int scaleid,mask;};
inline Option search(const double* x,const double* d,int s,int families) {
    alignas(64) double delta[N];
    const double u=scale(s),inv=1/u;
    double total=0;
    #pragma omp simd reduction(+:total)
    for(int j=0;j<N;j++){
        const double v=x[j]*inv;
        const double a=double(4*pick(v,-29)-29)*u-x[j];
        const double b=double(4*pick(v,-31)-31)*u-x[j];
        delta[j]=d[j]*(a*a-b*b);
        total+=d[j]*(a*a+b*b);
    }
    double best=-1;
    int key=0;
    if(families==0){
        double r=0;for(double a:delta)r+=a;
        best=std::abs(r);key=32*(r>0);
    }else{
        for(int root=0;root<families;root++){
            alignas(64) double t[N];
            #pragma omp simd
            for(int i=0;i<N;i++)t[i]=double(offsets.offset[root*64][i]+30)*delta[i];
            walsh(t);
            for(int i=0;i<N;i++)if(std::abs(t[i])>best){
                best=std::abs(t[i]);key=root*64+32*(t[i]>0)+i;
            }
        }
    }
    return {std::max(0.,(total-best)*.5),s,key};
}
inline int nearest(double s){
    if(s<=scale(1))return 1;
    if(s>=scale(255))return 255;
    int k=std::clamp(int(_cvtss_sh(float(s),0))>>6,1,254);
    if(scale(k)>s)k=std::max(1,k-1);
    return k+(2*s>double(scale(k))+scale(k+1));
}
struct Group{
    int k,c;
    int q[N];
    void set(const double *x,const Option&z){
        k=z.scaleid;c=z.mask;
        double inv=1./scale(k);
        for(int j=0;j<N;j++)q[j]=pick(x[j]*inv,offsets.offset[c][j]);
    }
    void load(const uint8_t*b){
        k=b[0];c=b[1];for(int j=0;j<N;j++)q[j]=code(b,j);
    }
    void store(uint8_t*b)const{
        b[0]=uint8_t(k);b[1]=uint8_t(c);
        for(int i=0;i<16;i++)b[i+2]=uint8_t(q[i]|(q[i+16]<<4));
    }
    double refine(const double *x,const double*H,int maxit){
        alignas(64) double r[N],z[N],h[N],dir[N];
        double step=scale(k);
        #pragma omp simd
        for(int i=0;i<N;i++){
            dir[i]=4*q[i]+offsets.offset[c][i];
            z[i]=dir[i]*step;r[i]=z[i]-x[i];
        }
        auto calc=[&](){
            for(int j=0;j<N;j++){
                double t=0;
                #pragma omp simd reduction(+:t)
                for(int i=0;i<N;i++)t+=H[N*j+i]*r[i];
                h[j]=t;
            }
        };
        calc();
        for(int it=0;it<maxit;it++){
            int at=-1,change=0;
            double low=0,advance=0;
            for(int j=0;j<N;j++){
                const double D=H[N*j+j],w=std::max(-double(q[j]),std::min(double(15-q[j]),-h[j]/(D*4*step)));
                const int a=int(std::nearbyint(w));
                double b=4*step*a;
                double v=b*(2*h[j]+D*b);
                if(v<low){low=v;at=j;change=a;advance=b;}
            }
            if(at<0)break;
            q[at]+=change;dir[at]+=4*change;r[at]+=advance;
            #pragma omp simd
            for(int i=0;i<N;i++)h[i]+=advance*H[at*N+i];
        }
        if(maxit){
            double A=0,G=0;
            for(int i=0;i<N;i++){
                double v=0;
                #pragma omp simd reduction(+:v)
                for(int j=0;j<N;j++)v+=H[N*i+j]*dir[j];
                A+=v*dir[i];G+=h[i]*dir[i];
            }
            if(A>0){
                const int j=nearest(step-G/A);
                if(j!=k){
                    double move=scale(j)-step;
                    if(move*(2*G+move*A)<0){
                        k=j;
                        for(int i=0;i<N;i++)r[i]=scale(k)*dir[i]-x[i];
                        calc();
                    }
                }
            }
        }
        double value=0;
        for(int i=0;i<N;i++)value+=h[i]*r[i];
        return value;
    }
};
inline void group(const double*x,const double*H,const double*d,uint8_t*b,bool init,int roots,int keep,int steps,int radius) {
    double peak=0;
    for(int j=0;j<N;j++)peak=std::max(peak,std::abs(x[j]));
    const int center=nearest(peak/30.);
    const int first=std::max(1,center-radius),last=std::min(255,center+radius);
    Option opt[Top];
    for(auto& v:opt)v={inf,0,0};
    for(int k=first;k<=last;k++){
        Option a=search(x,d,k,roots);
        if(a.loss>=opt[keep-1].loss)continue;
        int j=keep-1;
        while(j>0 && a.loss<opt[j-1].loss){opt[j]=opt[j-1];j--;}
        opt[j]=a;
    }
    double best=inf;
    Group win{},u;
    if(!init){
        win.load(b);best=win.refine(x,H,0);
        u=win;
        const double r=u.refine(x,H,steps);
        if(r<best){win=u;best=r;}
    }
    for(int j=0;j<keep&&opt[j].scaleid;j++){
        u.set(x,opt[j]);
        const double r=u.refine(x,H,steps);
        if(r<best){best=r;win=u;}
    }
    win.store(b);
}
}
extern "C" int mask_fit(int m,int init,int roots,int keep,int steps,int radius,int threads,const double*target,const double*H,uint8_t*bytes,float*out){
    if(m<1||roots<0||roots>4||keep<1||keep>Top||steps<0||radius<0||threads<1)return 1;
    double d[N];
    for(int j=0;j<N;j++){
        d[j]=H[j*N+j];if(!(d[j]>0.))return 2;
    }
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for(int r=0;r<m;r++){
        uint8_t* b=bytes+r*18;
        group(target+r*N,H,d,b,init,roots,keep,steps,radius);
        unroll(b,out+N*r);
    }
    return 0;
}
extern "C" int mask_diag(int m,int roots,const double*x,const double*d,const uint8_t*scaleid,uint8_t*indices,double*loss) {
    if(m<1||roots<0||roots>4)return 1;
    for(int r=0;r<m;r++){
        if(!scaleid[r])return 2;
        auto a=search(x+32*r,d+32*r,scaleid[r],roots);
        indices[r]=a.mask;loss[r]=a.loss;
    }
    return 0;
}
