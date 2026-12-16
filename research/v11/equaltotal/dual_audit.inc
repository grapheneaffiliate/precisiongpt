    // Separate check of the entire witness. Uses no choices from the
    // triangular construction, only proposed L and the integer price y.
    template<class V>
    bool check_witness(const V* v, const int64_t L[][2*MAX], int dim, I slack, const int64_t* y) const {
        I debit[MAX]={},budget=slack;
        for(int a=0;a<dim;a++){
            if(absolute(I(y[a]))>(I(1)<<56))return false;
            budget-=I(y[a])*y[a];
            if(budget<0)return false;
            I diag=-v[a].diagonal;
            for(int j=0;j<=a;j++){
                if(absolute(I(L[a][j]))>(I(1)<<57))return false;
                diag+=I(L[a][j])*(I(L[a][j])-2*I(y[j]));
            }
            int i=v[a].i,ia=v[a].a,ir=v[a].base;
            debit[i]=std::max(debit[i],diag);
            for(int b=0;b<a;b++){
                int l=v[b].i,lb=v[b].a,lr=v[b].base;
                if(i==l)continue;
                I remain=e[i][l][ia][lb]+e[i][l][ir][lr]-e[i][l][ia][lr]-e[i][l][ir][lb];
                for(int j=0;j<=b;j++)remain-=I(L[a][j])*L[b][j];
                if(remain<0)return false;
            }
        }
        for(int i=0;i<n;i++){budget-=debit[i];if(budget<0)return false;}
        return true;
    }
    int64_t price_wins=0,nonzero_price=0;

