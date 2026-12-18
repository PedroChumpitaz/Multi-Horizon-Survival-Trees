#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>
using namespace std;
constexpr int K=8;
using Loss=array<double,K+2>;
struct Stats {
    double w[K]{}, y[K]{};
    int n=0, active[K]{};
    void accumulate_stats(const Stats& b, int sign=1) {
        n+=sign*b.n;
        for(int k=0;k<K;k++){active[k]+=sign*b.active[k]; w[k]+=sign*b.w[k]; y[k]+=sign*b.y[k];}
    }
};
Loss cost(const Stats& a, int minimum) {
    Loss c{};
    double w[K], y[K];
    int m=0;
    for(int k=0;k<K;k++){
        if(a.w[k]<=1e-12) continue;
        c[k]=a.y[k]*(1-a.y[k]/a.w[k]);
        c[K]+=c[k];
        w[m]=a.w[k]; y[m]=a.y[k]; ++m;
        while(m>1 && y[m-2]*w[m-1]<y[m-1]*w[m-2]){
            --m; w[m-1]+=w[m]; y[m-1]+=y[m];
        }
    }
    for(int j=0;j<m;j++) c[K+1]+=y[j]*(1-y[j]/w[j]);
    for(int k=0;k<K;k++) if(a.active[k]<minimum) c[k]=INFINITY;
    if(a.n<minimum) c[K]=c[K+1]=INFINITY;
    return c;
}
void improve(Loss& best,const Loss& left,const Loss& right){
    for(int k=0;k<K+2;k++) best[k]=min(best[k],left[k]+right[k]);
}
int main(){
    int n,p,leaf;
    if(!(cin>>n>>p>>leaf)||n<4*leaf||leaf<1||p<1) return 1;
    double alpha[K];
    for(auto& a:alpha) cin>>a;
    vector<vector<double>> x(p,vector<double>(n));
    vector<Stats> rows(n);
    Stats total;
    for(int i=0;i<n;i++){
        for(auto& col:x) cin>>col[i];
        auto& r=rows[i]; r.n=0;
        for(auto& z:r.y) cin>>z;
        for(int k=0;k<K;k++){
            cin>>r.w[k]; r.active[k]=r.w[k]>0; if(r.active[k]) r.n=1; r.w[k]*=alpha[k]; r.y[k]*=r.w[k];
        }
        total.accumulate_stats(r);
    }
    if(!cin) return 2;
    vector<vector<int>> order(p,vector<int>(n));
    for(int j=0;j<p;j++){
        auto& idx=order[j]; iota(idx.begin(),idx.end(),0);
        sort(idx.begin(),idx.end(),[&](int a,int b){return x[j][a]<x[j][b];});
    }
    Loss best[4]; for(auto& b:best) b.fill(INFINITY);
    best[0]=cost(total,leaf);
    for(int j=0;j<p;j++){
        Stats left;
        for(int q=0;q<n-leaf;q++){
            int id=order[j][q]; left.accumulate_stats(rows[id]);
            double t=x[j][id];
            if(left.n<leaf || t==x[j][order[j][q+1]]) continue;
            Stats right=total; right.accumulate_stats(left,-1);
            Loss a=cost(left,leaf),b=cost(right,leaf),split[2];
            improve(best[1],a,b);
            for(auto& s:split) s.fill(INFINITY);
            for(int h=0;h<p;h++){
                Stats low[2],high[2]={left,right};
                int previous[2]={-1,-1};
                for(int i:order[h]){
                    int side=x[j][i]>t;
                    auto& l=low[side]; auto& r=high[side];
                    if(l.n>=leaf && r.n>=leaf && x[h][previous[side]]<x[h][i])
                        improve(split[side],cost(l,leaf),cost(r,leaf));
                    l.accumulate_stats(rows[i]); r.accumulate_stats(rows[i],-1);
                    previous[side]=i;
                }
            }
            improve(best[2],a,split[1]); improve(best[2],split[0],b);
            improve(best[3],split[0],split[1]);
        }
    }
    cout.precision(17);
    for(int m=0;m<4;m++){
        auto& b=best[m];
        if(!isfinite(b[K+1])) return 3;
        cout<<m<<','<<accumulate(b.begin(),b.begin()+K,0.)<<','<<b[K]<<','<<b[K+1];
        for(int k=0;k<K;k++) cout<<','<<b[k];
        cout<<'\n';
    }
}
