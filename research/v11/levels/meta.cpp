// A strong GGML control. Search a grid for fixed code directions.
#include "../equaltotal/propose.cpp"
extern "C" int metadata(int n,int domain,const double* terms,double* out){
    using namespace proposed;
    for(int i=0;i<n;i++){
        const double *c=terms+7*i;
        const auto A=c[0],B=c[1],C=c[2],u=c[3],v=c[4];
        double x=c[5],y=c[6];
        auto loss=[&](double p,double q){return (A*p+2*B*q-2*u)*p+(C*q-2*v)*q;};
        auto best=loss(x,y);
        if(domain==0){
            // Exact bounded integer product search. If C vanishes the
            // offset direction is absent, so keep its stored value.
            for(int a=0;a<64;a++){
                double z=C>0?std::clamp(std::nearbyint((v-B*a)/C),0.,63.):y;
                auto value=loss(a,z);
                if(value<best){best=value;x=a;y=z;}
            }
        }else if(A>0 && C>0 && A*C>B*B){
            auto z=joint(A,B,C,u,v,0,0);
            if(z.visited>0 && z.x>0 && z.y>0 && loss(z.x,z.y)<best){x=z.x;y=z.y;}
        }
        if(!std::isfinite(x+y))return -1;
        out[i*2]=x;out[i*2+1]=y;
    }
    return 0;
}
