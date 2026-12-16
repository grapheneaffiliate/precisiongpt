    // Given any off-diagonally feasible L, strict integer price evaluation
    // certifies a node. A coordinate relaxation supplies only a suggestion.
    template<class V>
    bool price(const V* v,const int64_t L[][2*MAX],int dim,I slack,int &suggestion) {
        constexpr int D=2*MAX;
        alignas(64) double A[D][D],h[D]={},delta[D],length[D],alpha[D]={};
        int mate[D],last[MAX];
        std::fill(last,last+n,-1);
        double biggest=0;
        for(int i=0;i<dim;i++){
            double d=0;
            #pragma omp simd reduction(+:d)
            for(int j=0;j<=i;j++){A[i][j]=double(L[i][j]);d+=A[i][j]*A[i][j];}
            length[i]=d;
            delta[i]=d-double(v[i].diagonal);
            int g=v[i].i;
            mate[i]=last[g];
            if(last[g]>=0)mate[last[g]]=i;
            last[g]=i;
            biggest=std::max(biggest,d);
        }
        if(biggest<=0||biggest>2.e32)return false;
        for(int pass=0;pass<6;pass++){
            for(int i=0;i<dim;i++){
                if(length[i]<=0)continue;
                double dot=0;
                #pragma omp simd reduction(+:dot)
                for(int j=0;j<=i;j++)dot+=A[i][j]*h[j];
                double step=(delta[i]*.5-dot)/length[i];
                double high=mate[i]<0?1:1-alpha[mate[i]];
                double q=std::max(0.,std::min(alpha[i]+step,high));
                step=q-alpha[i];if(step==0)continue;
                alpha[i]=q;
                #pragma omp simd
                for(int j=0;j<=i;j++)h[j]+=step*A[i][j];
            }
            double primal=0;
            for(int i=0;i<dim;i++)primal+=alpha[i]*delta[i]-h[i]*h[i];
            if(pass>=1 && primal>double(slack)+1.e-9*biggest)break;
            if(pass%2==0)continue;
            // Preliminary test before a completely independent integer evaluation.
            double def[MAX]={},estimate=0;
            for(int i=0;i<dim;i++){
                double dot=0;
                #pragma omp simd reduction(+:dot)
                for(int j=0;j<=i;j++)dot+=A[i][j]*h[j];
                def[v[i].i]=std::max(def[v[i].i],delta[i]-2*dot);
                estimate+=h[i]*h[i];
            }
            for(int i=0;i<n;i++)estimate+=def[i];
            if(estimate>double(slack)+biggest*1.e-9)continue;
            int64_t y[D];
            bool shifted=false;
            for(int i=0;i<dim;i++){
                if(!(std::abs(h[i])<double(int64_t(1)<<56)))return false;
                y[i]=std::llround(h[i]);
                shifted|=(y[i]!=0);
            }
            if(check_witness(v,L,dim,slack,y)){
                price_wins++;nonzero_price+=shifted;return true;
            }
        }
        double high=0;
        for(int i=0;i<dim;i++){
            double level=alpha[i]*(1-alpha[i])*std::min(length[i],double(norm[v[i].i][v[i].a][v[i].base]));
            if(level>high){high=level;suggestion=v[i].i;}
        }
        return false;
    }

