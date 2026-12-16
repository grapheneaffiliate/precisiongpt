#include "dual_audit.inc"
#include "shift.inc"
    // A discrete copositivity certificate. Work around a feasible point r.
    // z_{i,a} is the binary indicator for switching variable i from r_i to a.
    // For the exact doubled change z^T M z, diagonal M_aa is twice the
    // one-switch change. Off-group entries are the two-switch interaction.
    // Entries between alternatives for the same variable are immaterial.
    //
    // Build an INTEGER triangular factor L by downward rounding. If every
    // needed pivot succeeds then each required entry of M - LL^T is >= 0,
    // which proves the sign on every nonnegative partial one-hot vector.
    // No eigenvalue, approximate gap or floating-point sign is trusted.
    static int64_t root_floor(I t) {
        if(t<=0)return 0;
        int64_t v=int64_t(std::sqrt((long double)t));
        while(I(v)*v>t)--v;
        while(I(v+1)*(v+1)<=t)++v;
        return v;
    }
    static I floor_div(I z,int64_t a) {
        return z>=0?z/a:-1-((-1-z)/a);
    }
    bool factored(const Labels& mask, int &suggestion){
        ++tries;
        Labels r=picks;
        for(int i=0;i<n;i++)if(!(mask[i]&(1<<r[i])))r[i]=first(mask[i]);
        bool stable=false;
        for(int step=0;step<10;step++){
            bool changed=false;
            for(int i=0;i<n;i++)if(!single(mask[i])){
                I val[3]={0,u[i][1],u[i][2]};
                for(int j=0;j<n;j++)if(i!=j&&r[j]){
                    val[1]+=e[i][j][1][r[j]];val[2]+=e[i][j][2][r[j]];
                }
                for(int a=0;a<3;a++)if((mask[i]&(1<<a))&&val[a]<val[r[i]]){
                    r[i]=a;changed=true;
                }
            }
            if(!changed){stable=true;break;}
        }
        const I cost=eval(r);
        if(cost<best){picks=r;best=cost;}
        if(!stable)return false;
        constexpr int D=2*MAX;
        struct Var {int i,a;I diagonal;int base;};
        Var v[D];
        int dim=0;
        for(int i=0;i<n;i++)if(!single(mask[i])){
            for(int a=0;a<3;a++)if((mask[i]&(1<<a))&&a!=r[i]){
                I t=u[i][a]-u[i][r[i]];
                for(int j=0;j<n;j++)if(j!=i&&r[j])
                    t+=e[i][j][a][r[j]]-e[i][j][r[i]][r[j]];
                if(t<0)return false;
                v[dim++]={i,a,2*t,r[i]};
            }
        }
        if(dim==0)return true;
        // Larger curvatures first. For an unsuccessful factor, branch on the first
        // coordinate to exhaust its diagonal, unless another strategy certifies it.
        std::sort(v,v+dim,[](const Var&a,const Var&b){
            if(a.diagonal!=b.diagonal)return a.diagonal>b.diagonal;
            if(a.i!=b.i)return a.i<b.i;
            return a.a<b.a;
        });
        int64_t L[D][D];I diag[D],spent[MAX];
        // A chosen pivot can buy a larger diagonal using any certified
        // unused constant cost. Only one state per group can use its share.
        for(int trial=0;trial<4;trial++){
            I spare=2*(cost-best),largest=-1;
            std::fill(spent,spent+n,I(0));
            for(int i=0;i<dim;i++)diag[i]=v[i].diagonal;
            bool ok=true;
            for(int s=0;s<dim&&ok;s++){
                const auto [i,a,initial,base]=v[s];
                I level=norm[i][a][r[i]];
                I guard=(trial==0?0:trial==1?level*2/5:trial==2?level/6:level/4);
                if(diag[s]<guard){
                    I inc=guard-diag[s];
                    I penalty=std::max(I(0),inc-spent[i]);
                    if(trial==1&&inc>largest){suggestion=i;largest=inc;}
                    if(penalty>spare){
                        if(trial!=1){ok=false;break;}
                    }
                    spare-=penalty;spent[i]+=penalty;diag[s]+=inc;
                }
                if(!ok)break;
                auto pivot=root_floor(diag[s]);L[s][s]=pivot;
                for(int t=s+1;t<dim;t++){
                    const auto [j,b,unused,basej]=v[t];
                    if(i==j){L[t][s]=0;continue;}
                    I y=e[i][j][a][b]-e[i][j][a][r[j]]-e[i][j][r[i]][b]+e[i][j][r[i]][r[j]];
                    for(int h=0;h<s;h++)y-=I(L[s][h])*L[t][h];
                    if(y>=0){
                        if(trial==2)y=(y*7)/8;
                        else if(trial==3)y=(y*3)/4;
                    }
                    if(!pivot&&y<0){ok=false;if(suggestion<0)suggestion=i;break;}
                    I allowed=pivot?floor_div(y,pivot):0;
                    if(absolute(allowed)>(I(1)<<57)){ok=false;if(suggestion<0)suggestion=j;break;}
                    int64_t c=int64_t(allowed);
                    L[t][s]=c;
                    diag[t]-=I(c)*c;
                    if(diag[t]<-spare-spent[j] && trial!=1){ok=false;if(suggestion<0)suggestion=j;break;}
                }
            }
            if(ok){
                const int64_t zero[D]={};
                int ignored=suggestion;
                if((spare>=0 && check_witness(v,L,dim,2*(cost-best),zero))||
                   (trial==1 && price(v,L,dim,2*(cost-best),ignored))){
                    success++;return true;
                }
            }
        }
        return false;
    }

