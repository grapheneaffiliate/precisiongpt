// Exact finite-scale objective for a change of one quantization code and the
// shared multiplier for its whole 32-vector. Floating arithmetic in double.
// Optional second neighborhood: all pairs of one-step moves in the same group.
// Called by optimize.py. This file is used only for post-training calibration.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cassert>
#include <omp.h>
#include <immintrin.h>
namespace {
constexpr int N=32;
constexpr double MAXHALF=65504.;
inline double nearest(double d) {
    // A conversion via float can round a tie in the wrong direction.
    // Also compare the adjacent half in the direction of the desired magnitude.
    double v=std::min(std::abs(d),MAXHALF);
    unsigned z=_cvtss_sh(float(v),_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    double a=_cvtsh_ss(z);
    if(a!=v) {
        unsigned y=a<v?z+1:z-1;
        double b=_cvtsh_ss(y);
        if(std::abs(b-v)<std::abs(a-v)) a=b;
    }
    return std::copysign(a,d);
}
struct Candidate {
    double value,scale;
    int j=-1,h=0,k=-1,t=0;
    int eval=0;
    void test(double A,double B,int i,int delta,int kk=-1,int dd=0){
        if(!(A>0.0))return;
        if(B*B<=value*A)return;
        ++eval;
        double alpha=nearest(B/A);
        double s=alpha*(2*B-alpha*A);
        if(s>value){
            value=s;scale=alpha;j=i;h=delta;k=kk;t=dd;
        }
    }
};
}
extern "C" int ray(int rows,int width,int steps,int pair,int threads,
     const float* Hess,const float* grad,int8_t* code,float* scales,
     float* output,double* statistics) {
    if(rows<1||width<32||width%32||steps<1||steps>128)return -1;
    alignas(64) double H[N][N];
    for(int a=0;a<N;a++) for(int b=0;b<N;b++) H[a][b]=Hess[a*width+b];
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int row=0;row<rows;row++) {
        const int pos=row*width;
        auto z=code+pos;
        double s=scales[pos/N];
        alignas(64) double v[N],R[N],beta[N],diag[N],lin[N],q[N];
        for(int i=0;i<N;i++)q[i]=z[i];
        for(int i=0;i<N;i++){
            double a=0;
            #pragma omp simd reduction(+:a)
            for(int j=0;j<N;j++)a+=H[i][j]*q[j];
            v[i]=a;beta[i]=s*a-grad[pos+i];
        }
        double total=0;
        int moved=0,screens=0,eval=0,np=0,loops=0;
        for(int pass=0;pass<steps;pass++){
            ++loops;
            double A=0,B=0;
            for(int i=0;i<N;i++){A+=v[i]*q[i];B+=beta[i]*q[i];}
            double F=s*(2*B-s*A);
            Candidate best{F,s};
            best.test(A,B,-1,0);
            // F0 is the score after optimizing the scale on the current ray.
            // B_h^2-F0*A_h bounds possible improvement even for any real scale.
            const double F0=best.value;
            const double rem=B-best.scale*A;
            const double C=rem*rem;
            for(int i=0;i<N;i++){
                double d=beta[i],ii=H[i][i];
                lin[i]=2*(B*d-F0*v[i]);
                diag[i]=d*d-F0*ii;
                // If concave and both nearest integer values are negative,
                // every more distant integer is also ruled out.
                const double tol=(std::abs(B*B)+std::abs(A*F0)+
                     std::abs(d*d)+std::abs(ii*F0))*1.e-12;
                if(diag[i]<=0&&C+diag[i]+std::abs(lin[i]) < -tol){screens++;continue;}
                for(int h=-8-z[i];h<=7-z[i];h++){
                    if(!h)continue;
                    double aa=A+h*(2*v[i]+h*ii),bb=B+h*d;
                    if(aa>std::abs(A)*1e-13) best.test(aa,bb,i,h);
                }
            }
            if(pair && (pair==2 || best.j<0)){
                // For each pair the four sign choices reduce to two absolute values.
                for(int i=0;i<N;i++)for(int k=i+1;k<N;k++){
                    double both=2*(beta[i]*beta[k]-F0*H[i][k]);
                    double upper=C+diag[i]+diag[k]+std::max(both+std::abs(lin[i]+lin[k]),-both+std::abs(lin[i]-lin[k]));
                    if(upper<-(std::abs(B*B)+std::abs(A*F0))*1e-12)continue;
                    for(int h=-1;h<=1;h+=2)for(int t=-1;t<=1;t+=2) {
                        if(z[i]+h < -8||z[i]+h>7||z[k]+t < -8||z[k]+t>7)continue;
                        double aa=A+2*(h*v[i]+t*v[k]+h*t*H[i][k])+H[i][i]+H[k][k];
                        if(aa>std::abs(A)*1e-13)best.test(aa,B+h*beta[i]+t*beta[k],i,h,k,t);
                    }
                }
            }
            eval+=best.eval;
            if(!(best.value>F))break;
            total+=best.value-F;
            s=best.scale;
            if(best.j<0)break; // conditional scale alone
            moved++;
            z[best.j]+=best.h;
            q[best.j]+=best.h;
            if(best.k>=0){np++;z[best.k]+=best.t;q[best.k]+=best.t;}
            for(int i=0;i<N;i++)v[i]+=H[best.j][i]*best.h+(best.k<0?0.:H[best.k][i]*best.t);
        }
        scales[pos/N]=float(s);
        for(int i=0;i<N;i++)output[pos+i]=float(s*z[i]);
        statistics[row*6+0]=total;statistics[row*6+1]=moved;
        statistics[row*6+2]=screens;statistics[row*6+3]=eval;statistics[row*6+4]=np;statistics[row*6+5]=loops;
    }
    return 0;
}

