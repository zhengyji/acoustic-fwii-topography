// Randomized <A x,y> = <x,A^T y> check of the COMPLETE time step.
#define TOPOPML_NO_MAIN
#include "normal_cpml.cpp"
#include <random>

int main(int argc,char** argv) {
    if (argc!=3) {
        std::cerr<<"check_state_transpose CASE OUTPUT.json\n";return 2;
    }
    try {
        CaseData c(argv[1],"evaluate");
        bool legacy=fs::exists(c.root/"legacy_boundary.txt");
        std::unique_ptr<NormalLayer> layer;
        if (!legacy) layer=std::make_unique<NormalLayer>(c);
        std::fill(c.wavelet.begin(),c.wavelet.end(),0.);
        std::mt19937_64 rng(20261019);std::uniform_real_distribution<double> random(-1.,1.);
        std::vector<double> rx(c.nspace),rz(c.nspace);
        for (std::size_t i=0;i<c.nspace;++i) {rx[i]=1e-3*random(rng);rz[i]=1e-3*random(rng);}
        EffectiveGradients g(c.inv_model,rx.data(),rz.data(),c.nspace);
        std::ostringstream report;report<<std::setprecision(17)<<"{\"trials\":[";
        double worst=0.;
        for (int trial=0;trial<6;++trial) {
            ForwardWorkspace w(c.nspace);NormalMemory m(c.nspace);
            AdjointWorkspace a(c.nspace);NormalAdjoint n(c.nspace);
            std::vector<std::vector<double>> x(10,std::vector<double>(c.nspace)),y=x;
            auto fill=[&](int component,const auto& ids) {
                for (auto id:ids) {x[component][id]=random(rng);y[component][id]=random(rng);}
            };
            for (std::size_t i=0;i<c.nspace;++i) if (c.active[i]) {
                x[0][i]=random(rng);x[1][i]=random(rng);y[0][i]=random(rng);y[1][i]=random(rng);
            }
            fill(2,c.inv_model.active_cpml_x);fill(3,c.inv_model.active_cpml_x);
            fill(4,c.inv_model.active_cpml_z);fill(5,c.inv_model.active_cpml_z);
            if (layer) for (int k=6;k<10;++k) fill(k,layer->ids);
            std::array<double*,10> state={w.p_previous(),w.p_current(),w.mem_px.data(),w.mem_pxx.data(),
                w.mem_pz.data(),w.mem_pzz.data(),m.first.data(),m.second.data(),m.tfirst.data(),m.tsecond.data()};
            std::array<double*,10> adj={a.adj_current.data(),a.adj_next.data(),a.adj_mem_px.data(),a.adj_mem_pxx.data(),
                a.adj_mem_pz.data(),a.adj_mem_pzz.data(),n.memory.first.data(),n.memory.second.data(),
                n.memory.tfirst.data(),n.memory.tsecond.data()};
            for (int k=0;k<10;++k) {parallel_copy(state[k],x[k].data(),c.nspace);parallel_copy(adj[k],y[k].data(),c.nspace);}
            if (legacy) {
                forward_step(c,c.inv_model,g.gx.data(),g.gz.data(),0,0,w);
                reverse_step(c,c.inv_model,g.gx.data(),g.gz.data(),a);
            } else {
                normal_step(c,c.inv_model,g,*layer,0,0,w,m);
                normal_reverse_step(c,c.inv_model,g,*layer,a,n);
            }
            state[0]=w.p_previous();state[1]=w.p_current();
            adj[0]=a.adj_previous_out.data();adj[1]=a.adj_current_out.data();
            long double lhs=0.,rhs=0.;
            for (int k=0;k<10;++k) for (std::size_t id=0;id<c.nspace;++id) {
                lhs+=static_cast<long double>(state[k][id])*y[k][id];
                rhs+=static_cast<long double>(x[k][id])*adj[k][id];
            }
            double error=static_cast<double>(std::abs(lhs-rhs)/std::max({std::abs(lhs),std::abs(rhs),1e-30L}));
            if (!std::isfinite(error) || !std::isfinite(lhs) || !std::isfinite(rhs))
                throw std::runtime_error("Nonfinite complete-state transpose check");
            worst=std::max(worst,error);
            if (trial) report<<",";
            report<<"{\"lhs\":"<<static_cast<double>(lhs)<<",\"rhs\":"<<static_cast<double>(rhs)<<",\"relative_error\":"<<error<<"}";
        }
        bool passed=std::isfinite(worst)&&worst<1e-10;
        report<<"],\"worst_relative_error\":"<<worst<<",\"passed\":"<<(passed?"true":"false")
              <<",\"scope\":\"All pressure levels and active memory components, random nonzero states, fixed variable Vp and nonzero Rx/Rz\"}\n";
        write_text_atomic(argv[2],report.str());std::cout<<report.str();return passed?0:1;
    } catch (const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
