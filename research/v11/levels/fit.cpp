// Extra palettes 3,4,5. Proposal generation only. Never infer a sign
// in the allocation search from a floating-point reconstruction error.
#include "../equaltotal/propose.cpp"
namespace ext {
using namespace proposed;
constexpr int levels[16]={-87,-66,-51,-39,-29,-20,-12,-4,4,12,20,29,39,51,66,87};
inline int nearest(double x) {
    double z=std::abs(x);
    int p=(z>8)+(z>16)+(z>24.5)+(z>34)+(z>45)+(z>58.5)+(z>76.5);
    return x>=0?8+p:7-p;
}
Direction nonlinear(const double H[][N],const double* target,const float* xc,int offset){
    double top=-std::numeric_limits<double>::infinity();
    Direction out{};
    alignas(64) double x[L],w[L],a[L];
    int ids[L]={},trial[L];
    double maxabs=0;
    for(int j=0;j<L;j++){
        x[j]=xc[offset+j];w[j]=H[offset+j][offset+j];
        maxabs=std::max(maxabs,std::abs(x[j]));
    }
    if(!maxabs)maxabs=1.;
    // The table is symmetric. Its signed scale need only start positive.
    for(double z:{.62,.73,.82,.90,.95,1.,1.05,1.11,1.18,1.26,1.35,1.46,1.59,1.75,1.95}){
        double inv=87./(maxabs*z);
        double A=0,B=0;
        for(int j=0;j<L;j++){
            trial[j]=nearest(x[j]*inv);
            double c=levels[trial[j]];
            A+=w[j]*c*c;B+=w[j]*c*x[j];
        }
        if(A>0&&B*B/A>top){
            top=B*B/A;std::copy(trial,trial+L,ids);
        }
    }
    for(int j=0;j<L;j++)out.q[j]=levels[ids[j]];
    double A=0,B=0;
    for(int j=0;j<L;j++){
        double tmp=0;
        #pragma omp simd reduction(+:tmp)
        for(int k=0;k<L;k++)tmp+=H[offset+j][offset+k]*out.q[k];
        a[j]=tmp;A+=tmp*out.q[j];B+=out.q[j]*target[offset+j];
    }
    out.s=A>0?near(B/A,5):0;
    for(int it=0;it<16;it++){
        double best=out.s*(2*B-out.s*A),B0=best,A0=A,T0=B,s0=out.s;
        int ix=-1,level=0;
        const double eps=(B-out.s*A)*(B-out.s*A);
        for(int j=0;j<L;j++){
            double v0=target[offset+j],diag=H[offset+j][offset+j];
            double p=v0*v0-B0*diag,r=2*(B*v0-B0*a[j]);
            // Use both actual neighbor displacements. A concave quadratic
            // nonpositive at both neighbors cannot win farther out.
            if(p<0){
                const double guard=-1.e-12*(std::abs(B*B)+std::abs(B0*A));
                auto no=[&](int i){
                    if(i<0||i>15)return true;
                    double h=levels[i]-out.q[j];return eps+h*(p*h+r)<guard;
                };
                if(no(ids[j]-1)&&no(ids[j]+1))continue;
            }
            for(int c=0;c<16;c++)if(c!=ids[j]){
                double h=levels[c]-out.q[j];
                double aa=A+h*(2*a[j]+h*diag),bb=B+h*v0;
                if(aa<=std::abs(A)*1.e-13||bb*bb<=best*aa)continue;
                double s=near(bb/aa,5),value=s*(2*bb-s*aa);
                if(value>best){best=value;A0=aa;T0=bb;s0=s;ix=j;level=c;}
            }
        }
        if(ix<0)break;
        double h=levels[level]-out.q[ix];
        out.q[ix]=levels[level];ids[ix]=level;out.s=s0;A=A0;B=T0;
        for(int j=0;j<L;j++)a[j]+=h*H[offset+ix][offset+j];
    }
    out.A=A;
    return out;
}
Direction linear(const double H[][N],const int8_t* codes,int off){
    Direction d{};
    for(int j=0;j<L;j++)d.q[j]=codes[off+j];
    for(int j=0;j<L;j++){
        double v=0;
        #pragma omp simd reduction(+:v)
        for(int i=0;i<L;i++)v+=H[off+j][off+i]*d.q[i];
        d.A+=d.q[j]*v;
    }
    return d;
}
}
extern "C" int extra(int rows,int width,int threads,const float* h,const float* grad,const float* z,
              const float* continuous,const int8_t* linear_codes,int8_t* codes,float* scales,int* queries){
    using namespace ext;
    int failed=0;
    #pragma omp parallel for num_threads(threads) schedule(dynamic,1) reduction(+:failed)
    for(int p=0;p<width/N;p++){
        alignas(64) double H[N][N];
        for(int a=0;a<N;a++)for(int b=0;b<N;b++)H[a][b]=h[(p*N+a)*width+p*N+b];
        for(int r=0;r<rows;r++){
            int begin=r*width+p*N;
            alignas(64) double T[N],V[N];
            for(int i=0;i<N;i++){
                double v=0,t=0;
                #pragma omp simd reduction(+:t)
                for(int j=0;j<N;j++)t+=H[i][j]*z[begin+j];
                #pragma omp simd reduction(+:v)
                for(int j=(i/L)*L;j<(i/L+1)*L;j++)v+=H[i][j]*z[begin+j];
                T[i]=t-grad[begin+i];V[i]=v-grad[begin+i];
            }
            Direction x[2]={linear(H,linear_codes+begin,0),nonlinear(H,V,continuous+begin,0)};
            Direction y[2]={linear(H,linear_codes+begin,L),nonlinear(H,V,continuous+begin,L)};
            for(int mode=0;mode<3;mode++){
                auto& a=x[mode!=1];auto& b=y[mode!=0];
                double v=0,w=0,B=0;
                for(int j=0;j<L;j++){
                    v+=T[j]*a.q[j];w+=T[j+L]*b.q[j];
                    double u=0;
                    #pragma omp simd reduction(+:u)
                    for(int l=0;l<L;l++)u+=H[j][l+L]*b.q[l];
                    B+=a.q[j]*u;
                }
                auto good=joint(a.A,B,b.A,v,w,5,5);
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

