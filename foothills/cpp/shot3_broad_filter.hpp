#pragma once
#include "temporal_filter.hpp"
#include "shot3_broad_coefficients.hpp"

namespace fwii {
class BroadKernels {
public:
    TemporalLowpass early, late;
    static constexpr int reference_nfft=24010; // scipy.fft.next_fast_len(2 * 12001)
    BroadKernels(int nt,double dt,bool fs): early(nt,dt,true,10.,40.),late(nt,dt,true,10.,40.) {
        if(nt>12001 || std::abs(dt-.0005)>1.e-14)
            throw std::invalid_argument("frozen survey filter needs dt=0.5 ms and at most 12001 samples");
        const double pi=std::acos(-1.);
        std::vector<double> h[2]={std::vector<double>(nt),std::vector<double>(nt)};
        for(int k=1;;++k) {
            const double f=k/(reference_nfft*dt);
            if(f>=40.) break;
            if(f<=5.) continue;
            const double envelope=.25*(1.-std::cos(pi*std::clamp((f-5.)/5.,0.,1.)))*
                                      (1.+std::cos(pi*std::clamp((f-30.)/10.,0.,1.)));
            const double u=(f-5.)*4.;
            const int i=std::min(139,int(u));
            double gain[2];
            for(int b=0;b<2;++b) {
                const auto& row=shot3_log_ratio[b];
                const double lr=row[i]+(u-i)*(row[i+1]-row[i]);
                gain[b]=2./reference_nfft*envelope*std::exp(std::min(0.,fs?lr:-lr));
            }
            for(int j=0;j<nt;++j) {
                const double cosine=std::cos((2.*pi*k/reference_nfft)*j);
                h[0][j]+=gain[0]*cosine; h[1][j]+=gain[1]*cosine;
            }
        }
        early.set_even_impulse(h[0]); late.set_even_impulse(h[1]);
    }
};

class BroadShot {
    const BroadKernels& kernels;
    std::vector<double> starts;
public:
    BroadShot(const BroadKernels& k, const std::vector<double>& offsets):kernels(k), starts(offsets) {
        for(auto& x:starts) x=.175+std::abs(x)/4400.+.5;
    }
    double dt() const { return kernels.early.dt(); }
    void run(std::vector<double>& x,int nr,bool adjoint) const {
        if(nr<=0 || starts.size()!=std::size_t(nr) || x.size()!=kernels.early.nt()*nr)
            throw std::invalid_argument("frozen filter geometry/gather mismatch");
        auto y=x;
        if(!adjoint) { kernels.early.apply_inplace(x,nr); kernels.late.apply_inplace(y,nr); }
        const double pi=std::acos(-1.);
        const int nt=int(kernels.early.nt());
#pragma omp parallel for schedule(static)
        for(int t=0;t<nt;++t) {
            for(int j=0;j<nr;++j) {
                const auto idx=std::size_t(t)*nr+j;
                const double u=t*dt()-starts[j];
                const double m=u<=0.?0.:u>=1.?1.:.5*(1.-std::cos(pi*u));
                if(adjoint) { x[idx]*=(1.-m); y[idx]*=m; }
                else x[idx]+=m*(y[idx]-x[idx]);
            }
        }
        if(adjoint) {
            kernels.early.apply_inplace(x,nr); kernels.late.apply_inplace(y,nr);
            for(std::size_t i=0;i<x.size();++i) x[i]+=y[i];
        }
    }
    void apply_inplace(std::vector<double>& x,int n) const { run(x,n,false); }
    void transpose_inplace(std::vector<double>& x,int n) const { run(x,n,true); }
};
}
