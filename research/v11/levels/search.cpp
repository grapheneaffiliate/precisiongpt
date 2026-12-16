// Six states per 64 weights. Certified against every edit of at most
// three pair states in a row. No global optimality claim for this extension.
#include "../equaltotal/solve_pairs.cpp"
#include <memory>
namespace edit {
using namespace solve;
constexpr int states=6;
struct Candidate{int i,a;I d;};
constexpr int cap=MAX*(states-1);
struct Changes {
    I gain=0;
    int n;
    Candidate x[3];
};
struct Edge{I cost[states][states];};
struct Search {
    int n;
    Edge edge[MAX][MAX];
    I unary[MAX][states];
    int64_t moves=0,triples=0,negative=0,checks=0,restarts=0;
    explicit Search(int n_):n(n_){}
    void setup(int k,const int32_t* H,const int64_t* G,const int32_t* d,int stride){
        // Never multiply two unbounded costs. All 64-term dot products
        // fit in int64, then all operations use signed 128-bit.
        alignas(64) int64_t buffer[states-1][64];
        for(int i=0;i<n;i++){
            unary[i][0]=0;
            for(int j=0;j<=i;j++){
                for(int a=0;a<states;a++){
                    auto& e=edge[i][j];auto& f=edge[j][i];
                    e.cost[0][a]=e.cost[a][0]=f.cost[0][a]=f.cost[a][0]=0;
                }
                for(int b=1;b<states;b++){
                    auto* vec=d+(b-1)*stride+64*j;
                    for(int h=0;h<64;h++)
                        buffer[b-1][h]=dot64(H+(64*i+h)*k+64*j,vec);
                }
                for(int a=1;a<states;a++){
                    if(i==j){
                        I val=0;
                        for(int h=0;h<64;h++)
                            val+=I(d[(a-1)*stride+64*i+h])*(I(buffer[a-1][h])+2*I(G[64*i+h]));
                        unary[i][a]=val;
                    }else for(int b=1;b<states;b++){
                        I val=0;
                        for(int h=0;h<64;h++)val+=I(d[(a-1)*stride+64*i+h])*buffer[b-1][h];
                        edge[i][j].cost[a][b]=edge[j][i].cost[b][a]=2*val;
                    }
                }
            }
        }
    }
    I eval(const Labels& x)const{
        I z=0;
        for(int i=0;i<n;i++){
            z+=unary[i][x[i]];
            for(int j=0;j<i;j++)z+=edge[i][j].cost[x[i]][x[j]];
        }
        return z;
    }
    Labels independent()const{
        Labels x{};
        for(int i=0;i<n;i++)x[i]=std::min_element(unary[i],unary[i]+states)-unary[i];
        return x;
    }
    inline I delta(const Labels&x,int i,int a)const{
        int r=x[i];I y=unary[i][a]-unary[i][r];
        for(int j=0;j<n;j++)if(i!=j&&x[j]){
            const auto& c=edge[i][j].cost;y+=c[a][x[j]]-c[r][x[j]];
        }
        return y;
    }
    inline I interaction(const Labels&x,const Candidate&p,const Candidate&q)const{
        int i=p.i,j=q.i,a=p.a,b=q.a;
        const auto& e=edge[i][j].cost;
        return e[a][b]+e[x[i]][x[j]]-e[a][x[j]]-e[x[i]][b];
    }
    bool minimize(Labels&x,int allowed){
        I cost=eval(x);
        for(int step=0;step<1000;step++){
            // Coordinate descent to eliminate all one-state violations.
            for(int pass=0;;pass++){
                bool done=true;
                if(pass>500)return false;
                for(int i=0;i<n;i++){
                    int id=x[i];I y=0;
                    for(int a=0;a<states;a++)if((allowed&(1<<a))&&a!=x[i]){
                        I z=delta(x,i,a);if(z<y){id=a;y=z;}
                    }
                    if(id!=x[i]){cost+=y;x[i]=id;done=false;moves++;}
                }
                if(done)break;
            }
            if(eval(x)!=cost)return false;
            Candidate v[cap];int cnt=0;
            for(int i=0;i<n;i++)for(int a=0;a<states;a++)if((allowed&(1<<a))&&a!=x[i]){
                I y=delta(x,i,a);if(y<0)return false;
                v[cnt++]={i,a,y};
            }
            Changes best{};
            // If a triple has negative cost at least one of its three
            // edges has 2*interaction + endpoint changes < 0.
            for(int a=0;a<cnt;a++)for(int b=0;b<a;b++){
                auto &p=v[a],&q=v[b];if(p.i==q.i)continue;
                I ab=interaction(x,p,q);checks++;
                I delta2=p.d+q.d+ab;
                if(delta2<best.gain){best={delta2,2,{p,q,{}}};}
                if(delta2+ab>=0)continue;
                negative++;
                for(int c=0;c<cnt;c++){
                    auto &r=v[c];if(r.i==p.i||r.i==q.i)continue;
                    I delta3=delta2+r.d+interaction(x,p,r)+interaction(x,q,r);triples++;
                    if(delta3<best.gain)best={delta3,3,{p,q,r}};
                }
            }
            if(best.gain==0)return true;
            for(int u=0;u<best.n;u++)x[best.x[u].i]=best.x[u].a;
            cost+=best.gain;if(eval(x)!=cost)return false;
            restarts++;
        }
        return false;
    }
    bool solve(const uint8_t* mix,uint8_t* answer,uint64_t* values,int64_t* stats){
        Labels shape{},full{},local=independent(),raw{},old{};
        raw.fill(5);
        std::copy(mix,mix+n,old.begin());
        if(!minimize(shape,0x39))return false; // 0,3,4,5
        full=shape;
        if(!minimize(full,0x3f))return false;
        // The better of the two feasible starts is retained after local optimization.
        if(!minimize(old,0x3f))return false;
        if(eval(old)<eval(full))full=old;
        // Always test the isolated choice as a potential starting point.
        Labels temp=local;
        if(!minimize(temp,0x3f))return false;
        if(eval(temp)<eval(full))full=temp;
        int offset=0;
        for(const auto& r:{shape,full,local,raw}){
            std::copy(r.begin(),r.begin()+n,answer+n*offset);
            I s=eval(r);
            values[2*offset]=uint64_t(U(s));values[2*offset+1]=uint64_t(U(s)>>64);
            offset++;
        }
        stats[0]=moves;stats[1]=checks;stats[2]=negative;stats[3]=triples;stats[4]=restarts;
        return eval(shape)<=0&&eval(full)<=std::min(eval(shape),eval(local));
    }
};
}
extern "C" int scan6(int m,int k,int nt,const int32_t* A,const int64_t* b,const int32_t* d,
        const uint8_t* mix,uint8_t* labels,uint64_t* costs,int64_t* stats){
    using namespace edit;
    if(m<1||k<64||k>3072||k%64||nt<1||int64_t(m)*k>100000000)return -1;
    for(int i=0;i<k;i++)for(int j=0;j<k;j++)
        if(A[i*k+j]!=A[j*k+i]||absolute(I(A[i*k+j]))>(I(1)<<26))return -2;
    for(int i=0;i<5*m*k;i++)if(absolute(I(d[i]))>(I(1)<<29))return -3;
    for(int i=0;i<m*k;i++)if(absolute(I(b[i]))>(I(1)<<61))return -4;
    for(int i=0;i<m*(k/64);i++)if(mix[i]>2)return -5;
    int failed=0;
    #pragma omp parallel num_threads(nt) reduction(+:failed)
    {
        std::unique_ptr<Search> search(new Search(k/64));
        #pragma omp for schedule(dynamic,4)
        for(int row=0;row<m;row++){
            auto& s=*search;
            s.moves=s.triples=s.negative=s.checks=s.restarts=0;
            s.setup(k,A,b+row*k,d+row*k,m*k);
            if(!s.solve(mix+row*(k/64),labels+row*4*(k/64),costs+8*row,stats+5*row))failed++;
        }
    }
    return failed;
}

