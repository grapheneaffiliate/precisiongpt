// Local optimizer. Models remain byte-compatible with the original CPU kernels.
// For each row, G starts as Z H - T. Each accepted change d on coordinate j adds d H_j to G.
// Grid spacings and code interval endpoints are fixed. A signed scale is permitted.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <omp.h>
extern "C" long long descent(int n,int k,int steps,int levels,int threads,
                       const float* H,const float* S,float* G,uint8_t* C,
                       const int* order,double* decreases) {
   long long count=0;
   #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:count)
   for(int i=0;i<n;++i) {
       float* g=G+(long)i*k;
       uint8_t* c=C+(long)i*k;
       const float* s=S+(long)i*k;
       double improve=0.0;
       for(int pass=0;pass<steps;pass++){
           int changes=0;
           for(int u=0;u<k;u++){
               int j=order[(pass&1)? k-1-u:u];
               const float step=s[j],diag=H[(long)j*k+j];
               if(step==0.0f || !(diag>0))continue;
               if(std::abs(g[j])<=.5f*std::abs(step)*diag)continue;
               int h=(int)std::nearbyint(std::clamp(-g[j]/(diag*step),float(-c[j]),float(levels-c[j])));
               if(!h)continue;
               float d=h*step;
               double better=-double(d)*(2.*g[j]+double(d)*diag);
               if(!(better>0.0))continue;
               c[j]+=h;
               const float* row=H+(long)j*k;
               #pragma omp simd
               for(int r=0;r<k;r++)g[r]+=d*row[r];
               changes++;improve+=better;
           }
           count+=changes;
           if(changes==0)break;
       }
       decreases[i]=improve;
   }
   return count;
}

