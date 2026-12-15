// Sparse binary adjacency slices; dense CP factors in row-major order.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <cblas.h>
#include <omp.h>

extern "C" void dposv_(const char*, const int*, const int*, double*, const int*, double*, const int*, int*);
using Matrix = std::vector<double>;
struct Graph {
    int id, n, layers;
    std::vector<std::array<int,3>> entries;
};

struct Result { double error; int sweeps, repairs; };

Result cp_fit(const Graph& g, int rank, bool verify, int max_sweeps) {
    const std::array<int,3> shape{g.layers,g.n,g.n};
    std::array<Matrix,3> f, gram;
    // The same initialization is used for every canonical tensor of the same shape.
    std::mt19937_64 rng(424242 + rank);
    const int square = rank*rank;
    auto update_gram = [&](int m) {
        cblas_dsyrk(CblasRowMajor,CblasUpper,CblasTrans,rank,shape[m],1.,
                    f[m].data(),rank,0.,gram[m].data(),rank);
    };
    for (int m=0;m<3;++m) {
        f[m].resize(shape[m]*rank);
        for (double& v:f[m]) v = (rng() >> 11) * 0x1.0p-53;
        gram[m].resize(square);
        update_gram(m);
    }
    Matrix lhs(square), previous_rhs, saved_lhs(square);
    const double norm_sq = g.entries.size();
    Result result{1.,0,0};
    Matrix tensor(g.layers*g.n*g.n,0.);
    for(const auto& e:g.entries) tensor[(e[0]*g.n+e[1])*g.n+e[2]]=1.;
    double prior = std::numeric_limits<double>::infinity();
    for (int it=0;it<max_sweeps;++it) {
        for (int m=0;m<3;++m) {
            int a=(m+1)%3, b=(m+2)%3;
            auto& target = f[m];
            std::fill(target.begin(),target.end(),0.);
            for (const auto& e:g.entries) {
                double* row = &target[e[m]*rank];
                const double* left = &f[a][e[a]*rank];
                const double* right = &f[b][e[b]*rank];
                #pragma omp simd
                for(int k=0;k<rank;++k) row[k] += left[k]*right[k];
            }
            for (int p=0;p<square;++p) lhs[p]=gram[a][p]*gram[b][p];
            saved_lhs=lhs;
            previous_rhs=target;
            int info=0;
            const char lower='L'; // row-major upper is column-major lower.
            dposv_(&lower,&rank,&shape[m],lhs.data(),&rank,target.data(),&rank,&info);
            if(info) {
                ++result.repairs;
                lhs=saved_lhs; target=previous_rhs;
                double maxdiag=0.;
                for(int k=0;k<rank;++k) maxdiag=std::max(maxdiag,lhs[k*rank+k]);
                for(int k=0;k<rank;++k) lhs[k*rank+k] += 1e-10*std::max(1.,maxdiag);
                dposv_(&lower,&rank,&shape[m],lhs.data(),&rank,target.data(),&rank,&info);
                if(info) throw std::runtime_error("singular normal equation after damping");
            }
            update_gram(m);
            if(m==2) {
                // Tiny tensors are prone to cancellation in the indirect norm.
                long double sse=0;
                for(int r=0;r<g.layers;++r) for(int u=0;u<g.n;++u) for(int v=0;v<g.n;++v) {
                    long double diff=tensor[(r*g.n+u)*g.n+v];
                    for(int k=0;k<rank;++k) diff-= (long double) f[0][r*rank+k]*f[1][u*rank+k]*f[2][v*rank+k];
                    sse+=diff*diff;
                }
                result.error=std::sqrt(sse/norm_sq);
                if (!std::isfinite(result.error)) throw std::runtime_error("nonfinite explicit CP error");
            }
            // Unit columns; the next mode's unconstrained solve absorbs their weights.
            Matrix scale(rank);
            for(int k=0;k<rank;++k) scale[k]=1./std::max(1e-60,std::sqrt(gram[m][k*rank+k]));
            for(int u=0;u<shape[m];++u) for(int k=0;k<rank;++k) target[u*rank+k]*=scale[k];
            for(int k=0;k<rank;++k) for(int j=k;j<rank;++j) gram[m][k*rank+j]*=scale[k]*scale[j];
        }
        result.sweeps=it+1;
        if(std::abs(result.error-prior)<1e-8) break;
        prior=result.error;
    }
    return result;
}

int main(int argc, char** argv) {
    if(argc!=3 && argc!=4) return 2;
    const int max_sweeps = argc==4 ? std::atoi(argv[3]) : 100;
    if(max_sweeps<1) return 2;
    std::ifstream input(argv[1]);
    std::ofstream output(argv[2]);
    if(!input || !output) return 2;
    std::vector<Graph> graphs;
    Graph g;
    int edges;
    while(input >> g.id >> g.n >> g.layers >> edges) {
        g.entries.clear();
        for(int j=0;j<edges;++j) {
            int r,u,v; input >> r >> u >> v;
            g.entries.push_back({r,u,v}); g.entries.push_back({r,v,u});
        }
        graphs.push_back(g);
    }
    if(graphs.empty()) return 2;
    output << std::setprecision(12);
    std::size_t done=0;
    #pragma omp parallel for schedule(dynamic)
    for(std::size_t i=0;i<graphs.size();++i) {
        std::array<Result,40> fits;
        for(int rank=1;rank<=40;++rank) fits[rank-1]=cp_fit(graphs[i],rank,graphs[i].id%251==0,max_sweeps);
        #pragma omp critical
        {
            output << graphs[i].id;
            for(const auto& f:fits) output << ' ' << f.error << ' ' << f.sweeps << ' ' << f.repairs;
            output << std::endl;
            if(++done%250==0) std::cerr << done << "/" << graphs.size() << "\n";
        }
    }
}
