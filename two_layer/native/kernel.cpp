// Same CSR IBM operator and checkpoint/replay recurrence as the Python reference.
// Local C++ backend: no MPI, optional row-wise OpenMP. No fast-math.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#define FWII_API __declspec(dllexport)
#else
#define FWII_API
#endif
struct CSR { int64_t n; const int64_t* row; const int32_t* col; const double* val; };
struct Spec { int64_t n, m, nt, nr, source, block; double dt, scale; int32_t gradient, threads; };
static thread_local std::string message;
static inline double dotrow(const CSR& a, int64_t i, const double* x) {
    double s=0.; for(int64_t j=a.row[i];j<a.row[i+1];++j) s+=a.val[j]*x[a.col[j]]; return s;
}
static void step(const Spec& s,const CSR& a,const double* pc,const double* old,
                 const double* cur,double* out,double source) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(s.threads>1) num_threads(s.threads)
    #endif
    for(int64_t i=0;i<s.m;++i) out[i]=dotrow(a,i,cur)+(i<s.n?pc[i]*old[i]:0.);
    out[s.source]+=source;
}
static void bounded(const Spec& s,const std::vector<double>& x) {
    for(int64_t i=0;i<s.m;++i)
        if(!std::isfinite(x[i]) || (i<s.n && std::abs(x[i])>1.e10))
            throw std::overflow_error("Nonfinite or unbounded trial wavefield");
}
extern "C" {
FWII_API const char* fwii_error(){return message.c_str();}
FWII_API int fwii_abi_version(){return 1;}
FWII_API int fwii_omp_enabled(){
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}
FWII_API int fwii_solve(const Spec* spec,const CSR* a,const CSR* at,const CSR* dx,const CSR* dz,
               const double* pc,const double* c,const double* source,const int64_t* receivers,
               const double* w2,const double* mask,const double* observed,
               double* data,double* loss,double* gx,double* gz) {
  try {
    const Spec& s=*spec;
    if(s.n<=0||s.m<s.n||s.nt<=0||s.nr<=0||s.block<=0||s.scale<=0||s.threads<1||s.source<0||s.source>=s.n)
        throw std::invalid_argument("Invalid native solve dimensions/normalization");
    const int64_t nc=(s.nt+s.block-1)/s.block, stride=s.n+s.m;
    std::vector<double> checkpoints(s.gradient?nc*stride:0);
    std::vector<double> old(s.m,0.),cur(s.m,0.),next(s.m,0.);
    for(int64_t it=0;it<s.nt;++it){
        if(s.gradient && it%s.block==0){
            double* dest=checkpoints.data()+(it/s.block)*stride;
            std::memcpy(dest,old.data(),s.n*sizeof(double));
            std::memcpy(dest+s.n,cur.data(),s.m*sizeof(double));
        }
        for(int64_t r=0;r<s.nr;++r) data[it*s.nr+r]=cur[receivers[r]];
        step(s,*a,pc,old.data(),cur.data(),next.data(),source[it]);
        old.swap(cur);cur.swap(next);
        if(it%500==0) bounded(s,cur);
    }
    bounded(s,cur);
    if(!s.gradient) return 0;
    *loss=0.;
    for(int64_t it=0;it<s.nt;++it) for(int64_t r=0;r<s.nr;++r){
        const double residual=data[it*s.nr+r]-observed[it*s.nr+r];
        *loss+=.5*s.dt*w2[it]*mask[r]*residual*residual/s.scale;
    }
    std::fill(gx,gx+s.n,0.);std::fill(gz,gz+s.n,0.);
    std::vector<double> adj(s.m,0.),prev_adj(s.n,0.),new_adj(s.m,0.);
    std::vector<double> pressure(std::min(s.block,s.nt)*s.n);
    for(int64_t b=nc-1;b>=0;--b){
        const int64_t start=b*s.block,stop=std::min(start+s.block,s.nt);
        const double* cp=checkpoints.data()+b*stride;
        std::memcpy(old.data(),cp,s.n*sizeof(double));
        std::memcpy(cur.data(),cp+s.n,s.m*sizeof(double));
        for(int64_t it=start;it<stop;++it){
            std::memcpy(pressure.data()+(it-start)*s.n,cur.data(),s.n*sizeof(double));
            step(s,*a,pc,old.data(),cur.data(),next.data(),source[it]);
            old.swap(cur);cur.swap(next);
        }
        for(int64_t it=stop-1;it>=start;--it){
            const double* p=pressure.data()+(it-start)*s.n;
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(s.threads>1) num_threads(s.threads)
            #endif
            for(int64_t i=0;i<s.n;++i){
                double q=-2*c[i]*adj[i];gx[i]+=q*dotrow(*dx,i,p);gz[i]+=q*dotrow(*dz,i,p);
            }
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(s.threads>1) num_threads(s.threads)
            #endif
            for(int64_t i=0;i<s.m;++i) new_adj[i]=dotrow(*at,i,adj.data())+(i<s.n?prev_adj[i]:0.);
            for(int64_t r=0;r<s.nr;++r) new_adj[receivers[r]]+=s.dt*w2[it]*mask[r]*
                                                       (data[it*s.nr+r]-observed[it*s.nr+r])/s.scale;
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(s.threads>1) num_threads(s.threads)
            #endif
            for(int64_t i=0;i<s.n;++i) prev_adj[i]=pc[i]*adj[i];
            adj.swap(new_adj);
        }
    }
    if(!std::isfinite(*loss)) throw std::overflow_error("Nonfinite loss");
    for(int64_t i=0;i<s.n;++i) if(!std::isfinite(gx[i])||!std::isfinite(gz[i]))
        throw std::overflow_error("Nonfinite gradient");
    return 0;
  }catch(const std::overflow_error& e){message=e.what();return 1;}
   catch(const std::exception& e){message=e.what();return 2;}
}
}
