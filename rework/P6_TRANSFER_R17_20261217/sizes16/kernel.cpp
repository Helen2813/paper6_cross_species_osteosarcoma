#include <algorithm>
#include <cmath>
#include <vector>
// Observations sorted by increasing distinct observed time. No patient file input.
extern "C" int uno(int n,int p,const double*t,const int*e,const int*fold,const double*x,double*out,int*qc){
    if(n<5||p<1||p>64)return -1;
    for(int i=1;i<n;i++)if(t[i]<=t[i-1])return -2;
    std::vector<double> events,weights(n);
    std::vector<int> test;
    int failed=0;
    for(int f=0;f<50;f++){
        const int *group=fold+(f/5)*n;
        events.clear();test.clear();
        double hi=0;
        for(int i=0;i<n;i++){
            if(group[i]==f%5)test.push_back(i);
            else {hi=t[i];if(e[i])events.push_back(t[i]);}
        }
        if(events.size()<2)return -3;
        double q=.8*(events.size()-1);
        int k=(int)q;
        double tau=std::min(std::nextafter(hi,0.),events[k]+(q-k)*(events[k+1]-events[k]));
        double g=1;int risk=n-test.size();
        for(int i=0;i<n && t[i]<=tau;i++){
            if(group[i]==f%5)weights[i]=1/(g*g);
            else {if(!e[i])g*=1.-1./risk;risk--;}
        }
        if(!(g>0))return -4;
        int pairs=0,early=0;
        double den=0;
        double* sum=out+f*p;
        std::fill(sum,sum+p,0.);
        for(int l=0;l+1<(int)test.size();l++){
            int i=test[l];
            if(t[i]>=tau)break;
            if(!e[i])continue;
            int m=test.size()-1-l;
            early++;pairs+=m;den+=m*weights[i];
            alignas(64) double counts[64]={};
            for(int r=l+1;r<(int)test.size();r++){
                int j=test[r];
                #pragma omp simd
                for(int a=0;a<p;a++){
                    double d=x[i*p+a]-x[j*p+a];
                    counts[a]+=(d>1.e-8?1.:0.)+(std::abs(d)<=1.e-8?.5:0.);
                }
            }
            for(int a=0;a<p;a++)sum[a]+=counts[a]*weights[i];
        }
        qc[2*f]=pairs;qc[2*f+1]=early;
        if(pairs<10||early<2)failed++;
        if(den>0)for(int a=0;a<p;a++)sum[a]/=den;
    }
    return failed;
}
