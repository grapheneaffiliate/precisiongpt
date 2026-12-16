// Fitting only. Layout [group,token,32] for expected exponential weights.
// No network or model loading. Call through head.py with checked arrays.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
extern "C" int choose_masks(int groups,int k,int tokens,int restrict4,
    const double* x,const double* scales,const int8_t* dir,
    const double* first,const double* tilted,const int8_t* code,
    const uint8_t* choices,uint8_t* masks){
    int errors=0;
    #pragma omp parallel for schedule(static) reduction(+:errors)
    for(int g=0;g<groups;g++){
        const double* z0=tilted+(long long)g*tokens*32;
        std::vector<double> z(z0,z0+tokens*32);
        std::vector<double> tanhs(tokens);
        for(int jj=0;jj<k;jj++){
            int j=restrict4?jj:k-1-jj;
            int n=g*k+j;
            const int8_t* d=dir+32*n;
            const int8_t* old=code+32*masks[n];
            const double scale=scales[n];
            alignas(64) double c[32];
            for(int r=0;r<32;r++)c[r]=-scale*first[32*n+r];
            // A fair remaining bit contributes cosh(x*s). For a fixed
            // old sign remove its (1+old*direction*tanh) tilt first.
            for(int t=0;t<tokens;t++){
                const double h=std::tanh(x[t*k+j]*scale);
                tanhs[t]=h;
                double* u=z.data()+32*t;
                if(!restrict4){
                    #pragma omp simd
                    for(int r=0;r<32;r++)u[r]/=(1.+double(old[r]*d[r])*h);
                }
                #pragma omp simd
                for(int r=0;r<32;r++)c[r]+=u[r]*h;
            }
            for(int r=0;r<32;r++)c[r]*=d[r];
            double best=std::numeric_limits<double>::infinity();
            int which=0;
            for(int m=0;m<(restrict4?4:256);m++){
                const int mask=restrict4?choices[4*n+m]:m;
                const auto* pat=code+32*mask;
                double dot=0;
                #pragma omp simd reduction(+:dot)
                for(int r=0;r<32;r++)dot+=c[r]*pat[r];
                if(dot<best){best=dot;which=mask;}
            }
            if(!std::isfinite(best))errors++;
            masks[n]=uint8_t(which);
            const int8_t* now=code+32*which;
            for(int t=0;t<tokens;t++){
                const double h=tanhs[t];
                double* u=z.data()+32*t;
                #pragma omp simd
                for(int r=0;r<32;r++)u[r]*=1.+double(now[r]*d[r])*h;
            }
        }
    }
    return errors;
}
