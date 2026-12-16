// Make two alternatives to each pair of 32-code Q4_0 groups. This is
// offline proposal generation, not the exact discrete allocation step.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>
namespace proposed {
constexpr int L=32,N=64;
inline double absword(int w){return _cvtsh_ss(unsigned(w));}
inline double near(double v,int shift){
    int step=1<<shift,last=0x7c00-step;
    double a=std::min(std::abs(v),absword(last));
    int n=int(_cvtss_sh(float(a),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC))&~(step-1);
    n=std::min(last,n);
    double pick=absword(n);
    if(n<last&&a>pick){
        auto b=absword(n+step);if(b-a<a-pick)pick=b;
    }
    return std::copysign(pick,v);
}
struct Direction {
    double q[L],s,A;
};
inline Direction fit32(const double H[][N],const double* target,const float* xc,int offset,int bits){
    // Several proposals from diagonal importance, followed by full conditional
    // optimization of code and multiplier. The actual width applies throughout.
    int hmax=1<<(bits-1),shift=bits==3?3:2;
    double top=-std::numeric_limits<double>::infinity();
    Direction d{};double q[L],v[L],w[L],a[L];
    for(int j=0;j<L;j++){v[j]=xc[offset+j];w[j]=H[offset+j][offset+j];}
    for(int sign:{1,-1}){
        double base=0;
        for(int j=0;j<L;j++)base=std::max(base,sign*v[j]/(sign*v[j]<0?-hmax:hmax-1));
        if(base==0)continue;
        for(double z:{.64,.76,.86,.92,.97,1.,1.05,1.12}){
            double inv=sign/(base*z);
            double A=0,B=0;
            for(int j=0;j<L;j++){
                q[j]=std::clamp(std::nearbyint(v[j]*inv),-double(hmax),double(hmax-1));
                A+=q[j]*w[j]*q[j];B+=q[j]*w[j]*v[j];
            }
            if(A<=0)continue;
            double value=B*B/A;
            if(value>top){std::copy(q,q+L,d.q);top=value;}
        }
    }
    for(int j=0;j<L;j++){
        double tmp=0;
        #pragma omp simd reduction(+:tmp)
        for(int k=0;k<L;k++)tmp+=H[j+offset][k+offset]*d.q[k];
        a[j]=tmp;
    }
    double A=0,B=0;
    for(int j=0;j<L;j++){A+=d.q[j]*a[j];B+=d.q[j]*target[offset+j];}
    d.s=A>0?near(B/A,shift):0;
    for(int it=0;it<12;it++){
        double best=d.s*(2*B-d.s*A),B0=best,A0=A,T0=B,s0=d.s;
        int idx=-1,amt=0;
        double eps=(B-d.s*A)*(B-d.s*A);
        for(int j=0;j<L;j++){
            double v0=target[j+offset],diag=H[j+offset][j+offset];
            double p=v0*v0-B0*diag,r=2*(B*v0-B0*a[j]);
            if(p<0&&eps+p+std::abs(r)<-1e-12*(std::abs(B*B)+std::abs(B0*A)))continue;
            for(int h=-hmax-int(d.q[j]);h<hmax-int(d.q[j]);h++){
                if(!h)continue;
                double aa=A+h*(2*a[j]+h*diag),bb=B+h*v0;
                if(aa<=std::abs(A)*1.e-13||bb*bb<=best*aa)continue;
                double s=near(bb/aa,shift),value=s*(2*bb-s*aa);
                if(value>best){best=value;A0=aa;T0=bb;s0=s;idx=j;amt=h;}
            }
        }
        if(idx<0)break;
        d.q[idx]+=amt;d.s=s0;A=A0;B=T0;
        for(int j=0;j<L;j++)a[j]+=amt*H[offset+idx][j+offset];
    }
    d.A=A;
    return d;
}
struct Scales {
    double x,y;int visited;
};
// Minimize the bivariate quadratic over the product of two finite half grids.
// Completing the square in the second coordinate restricts the first to a small
// interval around its continuous optimizer. Every unvisited first coordinate
// has a worse even-continuous lower bound. Distances are measured from the center.
inline Scales joint(double A,double B,double C,double v,double w,int xshift,int yshift){
    if(!(A>0&&C>0))return {A>0?near(v/A,xshift):0,C>0?near(w/C,yshift):0,1};
    const double m=B/C, curvature=A-m*B;
    if(!(curvature>0.))return {NAN,NAN,-1};
    const double xstar=(v-m*w)/curvature;
    double best=std::numeric_limits<double>::infinity();
    Scales choice{0.,0.,0};
    auto try_x=[&](double x){
        double lower=curvature*(x-xstar)*(x-xstar);
        if(lower>best*(1.+1e-12))return false;
        double t=(w-B*x)/C,y=near(t,yshift);
        double value=lower+C*(y-t)*(y-t);
        if(value<best){choice.x=x;choice.y=y;best=value;}
        choice.visited++;
        return true;
    };
    int step=1<<xshift,end=0x7c00-step;
    double x0=near(xstar,xshift);
    int pos=int(_cvtss_sh(float(std::abs(x0)),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
    if(x0<0)pos=-pos;
    try_x(x0);
    for(int sign:{-1,1})
        for(int j=pos+sign*step;std::abs(j)<=end;j+=sign*step)
            if(!try_x(j<0?-absword(-j):absword(j)))break;
    return choice;
}
}
extern "C" int pairscales(int n,double* terms,double* result){
    using namespace proposed;
    for(int i=0;i<n;i++){
        double* t=terms+i*5;auto q=joint(t[0],t[1],t[2],t[3],t[4],3,2);
        result[3*i]=q.x;result[3*i+1]=q.y;result[3*i+2]=q.visited;
    }
    return 0;
}
extern "C" int propose(int rows,int width,int threads,const float* h,const float* grad,const float* z,
          const float* continuous,int8_t* codes,float* scales,int* queries){
    using namespace proposed;
    if(rows<1||width%N||threads<1)return -1;
    int failed=0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:failed)
    for(int p=0;p<width/N;p++){
        alignas(64) double H[N][N];
        for(int a=0;a<N;a++)for(int b=0;b<N;b++)H[a][b]=h[(p*N+a)*width+p*N+b];
        for(int r=0;r<rows;r++){
            int begin=r*width+p*N;
            alignas(64) double T[N];
            for(int i=0;i<N;i++){
                double y=0;
                #pragma omp simd reduction(+:y)
                for(int j=0;j<N;j++)y+=H[i][j]*z[begin+j];
                T[i]=y-grad[begin+i];
            }
            // The conditional 32-coordinate target removes the other
            // 32 coordinates at their unchanged reference values.
            double V[N];
            for(int i=0;i<N;i++){
                double y=0;
                for(int j=(i/L)*L;j<(i/L+1)*L;j++)y+=H[i][j]*z[begin+j];
                V[i]=y-grad[begin+i];
            }
            for(int mode=0;mode<2;mode++){
                auto a=fit32(H,V,continuous+begin,0,mode?5:3);
                auto b=fit32(H,V,continuous+begin,L,mode?3:5);
                double v=0,w=0,B=0;
                for(int j=0;j<L;j++){
                    v+=T[j]*a.q[j];w+=T[j+L]*b.q[j];
                    double u=0;
                    #pragma omp simd reduction(+:u)
                    for(int l=0;l<L;l++)u+=H[j][l+L]*b.q[l];
                    B+=a.q[j]*u;
                }
                auto good=joint(a.A,B,b.A,v,w,mode?2:3,mode?3:2);
                if(good.visited<0||!std::isfinite(good.x+good.y)){failed++;continue;}
                int offset=mode*rows*width+begin;
                for(int j=0;j<L;j++){codes[offset+j]=int8_t(a.q[j]);codes[offset+L+j]=int8_t(b.q[j]);}
                scales[offset/L]=float(good.x);scales[offset/L+1]=float(good.y);
                queries[offset/N]=good.visited;
            }
        }
    }
    return failed;
}

