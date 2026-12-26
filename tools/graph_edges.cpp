// Independent check for short standard peptides. One unique sequence per line.
// Print i,j,contained,overhang for pairs passing either rule, in input order.
// Threshold is fixed at 13/20 = 0.65. No labels, clustering or training here.
#include <iostream>
#include <iomanip>
#include <vector>
#include <unordered_set>
#include <string>
#include <cstdint>
#include <utility>
#include <algorithm>
using U=std::uint64_t;
struct Peptide {U bits; int n;};
int main(int argc, char **argv){
    // In max-similarity mode each unique line is SEQUENCE SPLIT.
    const bool maxsim=argc==2;
    const std::string mode=maxsim?argv[1]:"edges";
    if(argc>2 || (maxsim && mode!="contained" && mode!="overhang"))return 2;
    std::vector<int> train, query;
    std::vector<Peptide> data;
    std::unordered_set<std::string> seen;
    std::string s;
    while(std::getline(std::cin,s)){
        if(!s.empty() && s.back()=='\r')s.pop_back();
        if(maxsim){
            auto j=s.find(' ');
            if(j==std::string::npos)return 1;
            auto split=s.substr(j+1);
            if(split=="train")train.push_back(data.size());
            else if(split=="test"||split=="valid")query.push_back(data.size());
            else return 1;
            s.resize(j);
        }
        if(s.empty()||s.size()>10||s.find_first_not_of("ACDEFGHIKLMNPQRSTVWY")!=std::string::npos||!seen.insert(s).second){
            std::cerr<<"Invalid or duplicate sequence on line "<<data.size()+1<<'\n';
            return 1;
        }
        U bits=0; int k=0;
        for(char c:s){bits|=U(c-'A'+1)<<(6*k);++k;}
        data.push_back({bits,k});
    }
    if(data.empty())return 1;
    U mask[11]={0};
    for(int i=1;i<=10;++i)mask[i]=(mask[i-1]<<6)|1;
    auto match=[&](U x,int n){
        // Nonzero 6-bit fields indicate mismatches. Fold each field into bit 0.
        x|=x>>3; x|=(x>>1)|(x>>2);
        return n-__builtin_popcountll(x & mask[n]);
    };
    if(maxsim){
        if(train.empty()||query.empty())return 1;
        std::vector<double> score(query.size());
        const bool protrude=mode=="overhang";
        #pragma omp parallel for schedule(dynamic,32)
        for(int k=0;k<int(query.size());++k){
            int num=0,den=1;
            for(auto j:train){
                auto a=data[query[k]], b=data[j];
                if(a.n<b.n)std::swap(a,b);
                // Skip overlaps mathematically unable to beat the running maximum.
                int required=(a.n*num)/den+1;
                if(b.n<required)continue;
                int best=0;
                for(int d=0;d<=a.n-b.n;++d)
                    best=std::max(best,match((a.bits>>(6*d))^b.bits,b.n));
                for(int n=b.n-1;protrude && n>=required && n>best;--n){
                    best=std::max(best,match((a.bits>>(6*(a.n-n)))^b.bits,n));
                    best=std::max(best,match((b.bits>>(6*(b.n-n)))^a.bits,n));
                }
                if(best>=required){num=best;den=a.n;}
            }
            score[k]=double(num)/den;
        }
        std::cout<<"row_id,max_similarity_to_train\n"<<std::setprecision(17);
        for(int k=0;k<int(query.size());++k)std::cout<<query[k]<<','<<score[k]<<'\n';
        return 0;
    }
    std::vector<std::vector<std::pair<int,bool>>> rows(data.size());
    int N=int(data.size());
    #pragma omp parallel for schedule(dynamic,64)
    for(int i=0;i<N;++i){
        for(int j=i+1;j<N;++j){
            auto a=data[i], b=data[j];
            if(a.n<b.n)std::swap(a,b);
            const int need=(13*a.n+19)/20;
            if(b.n<need)continue;
            bool inside=false, pass=false;
            for(int d=0;d<=a.n-b.n;++d)
                if(match((a.bits>>(6*d))^b.bits,b.n)>=need){inside=true;break;}
            pass=inside;
            for(int n=b.n-1; n>=need&&!pass; --n){
                pass=match((a.bits>>(6*(a.n-n)))^b.bits,n)>=need ||
                     match((b.bits>>(6*(b.n-n)))^a.bits,n)>=need;
            }
            if(pass)rows[i].emplace_back(j,inside);
        }
    }
    std::cout<<"i,j,contained,overhang\n";
    for(int i=0;i<N;++i)
        for(auto item:rows[i])
            std::cout<<i<<','<<item.first<<','<<item.second<<",1\n";
}
