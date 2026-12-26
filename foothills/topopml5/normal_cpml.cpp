// Local-normal CFS-MPML with its own exact discrete transpose. The legacy
// adjoint is used ONLY for the explicitly marked IBM free-surface case.
// Reuse the exact production FD stencils, input format, and side/bottom CPML.
#define main legacy_backend_main
#include "../cpp/fwii_hybrid_backend.cpp"
#undef main

#if defined(CANADIAN_SINGLE_SHOT) && !defined(FWII_NO_MPI)
#error "The single-shot Slurm launcher requires FWII_NO_MPI"
#endif

struct NormalLayer {
    std::vector<double> nx, nz, a, b, ta, tb;
    std::vector<std::size_t> ids;
    explicit NormalLayer(const CaseData& c) {
        auto read = [&](const char* name) {
            return read_raw<double>(c.root / "static" / name, c.nspace);
        };
        nx=read("normal_x.f64"); nz=read("normal_z.f64");
        a=read("normal_a.f64"); b=read("normal_b.f64");
        if (fs::exists(c.root/"static/tangent_a.f64")) {
            ta=read("tangent_a.f64"); tb=read("tangent_b.f64");
        } else { ta.assign(c.nspace,0.);tb.assign(c.nspace,1.); }
        for (std::size_t i=0;i<c.nspace;++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || b[i]<0 || b[i]>1)
                throw std::runtime_error("invalid normal CPML coefficients");
            if (a[i]!=0) {
                if (std::abs(nx[i]*nx[i]+nz[i]*nz[i]-1)>1e-8)
                    throw std::runtime_error("normal is not a unit vector");
                ids.push_back(i);
            }
        }
    }
};

struct NormalMemory {
    Buffer<double> first, second, tfirst, tsecond, cx, cz, div, nn;
    explicit NormalMemory(std::size_t n)
        : first(n),second(n),tfirst(n),tsecond(n),cx(n),cz(n),div(n),nn(n) {
        for (auto* v : {&first,&second,&tfirst,&tsecond,&cx,&cz,&div,&nn})
            parallel_fill(v->data(),n,0.);
    }
};

// A pointwise fourth-order derivative; matches production's zero exterior
// wavefield extension (material coefficients use a different edge extension).
inline double point_d1(const CaseData& c,const double* v,std::size_t id,bool x) {
    int ix=static_cast<int>(id%c.nx), iz=static_cast<int>(id/c.nx);
    auto at=[&](int k) {
        int jx=x?ix+k:ix;
        int jz=x?iz:iz+k;
        if (jx<0 || jx>=c.nx || jz<0 || jz>=c.nz) return 0.;
        return v[static_cast<std::size_t>(jz)*c.nx+jx];
    };
    return (D1_M2*at(-2)+D1_M1*at(-1)+D1_P1*at(1)+D1_P2*at(2))
           *(x?c.inv_dx:c.inv_dz);
}

void normal_step(const CaseData& c,const ModelData& model,
                 const EffectiveGradients& g,const NormalLayer& layer,
                 int shot,int it,ForwardWorkspace& w,NormalMemory& m) {
    const double* p=w.p_current();
    // Keep the established independent x and bottom-z CPML recurrences.
    derivative_d1_d2_x(c,p,w.px.data(),w.pxx.data(),false);
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(model.active_cpml_x.size());++k) {
        auto id=model.active_cpml_x[k];
        w.mem_px[id]=model.active_cpml_x_b[k]*w.mem_px[id]+model.active_cpml_x_a[k]*w.px[id];
        w.px[id]+=w.mem_px[id];
    }
    derivative_d1_x(c,w.mem_px.data(),w.temporary.data(),false);
#pragma omp parallel for schedule(static)
    for (std::int64_t i=0;i<static_cast<std::int64_t>(c.nspace);++i) w.pxx[i]+=w.temporary[i];
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(model.active_cpml_x.size());++k) {
        auto id=model.active_cpml_x[k];
        w.mem_pxx[id]=model.active_cpml_x_b[k]*w.mem_pxx[id]+model.active_cpml_x_a[k]*w.pxx[id];
        w.pxx[id]+=w.mem_pxx[id];
    }
    derivative_d1_d2_z(c,p,w.pz.data(),w.pzz.data(),false);
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(model.active_cpml_z.size());++k) {
        auto id=model.active_cpml_z[k];
        w.mem_pz[id]=model.active_cpml_z_b[k]*w.mem_pz[id]+model.active_cpml_z_a[k]*w.pz[id];
        w.pz[id]+=w.mem_pz[id];
    }
    derivative_d1_z(c,w.mem_pz.data(),w.temporary.data(),false);
#pragma omp parallel for schedule(static)
    for (std::int64_t i=0;i<static_cast<std::int64_t>(c.nspace);++i) w.pzz[i]+=w.temporary[i];
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(model.active_cpml_z.size());++k) {
        auto id=model.active_cpml_z[k];
        w.mem_pzz[id]=model.active_cpml_z_b[k]*w.mem_pzz[id]+model.active_cpml_z_a[k]*w.pzz[id];
        w.pzz[id]+=w.mem_pzz[id];
    }
    // Tensor gradient stretch T = I + (1/s_n-1) n n^T.
    // First recurrence changes BOTH physical gradient components on slopes.
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(layer.ids.size());++k) {
        auto id=layer.ids[k]; double nx=layer.nx[id],nz=layer.nz[id];
        m.first[id]=layer.b[id]*m.first[id]+layer.a[id]*(nx*w.px[id]+nz*w.pz[id]);
        m.tfirst[id]=layer.tb[id]*m.tfirst[id]+layer.ta[id]*(-nz*w.px[id]+nx*w.pz[id]);
        m.cx[id]=nx*m.first[id]-nz*m.tfirst[id];
        m.cz[id]=nz*m.first[id]+nx*m.tfirst[id];
    }
    derivative_d1_x(c,m.cx.data(),m.div.data(),false);
    derivative_d1_z(c,m.cz.data(),w.temporary.data(),false);
#pragma omp parallel for schedule(static)
    for (std::int64_t i=0;i<static_cast<std::int64_t>(c.nspace);++i) m.div[i]+=w.temporary[i];
    // Apply the second normal stretch to divergence of the corrected gradient.
    // Derivatives act on n*memory, retaining the spatial change of the normal.
    // Direct Dxx/Dzz preserve the established interior discretization exactly.
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(layer.ids.size());++k) {
        auto id=layer.ids[k]; double nx=layer.nx[id],nz=layer.nz[id];
        double mixed=nx*nz==0?0.:point_d1(c,w.pz.data(),id,true);
        double nn=nx*nx*w.pxx[id]+2*nx*nz*mixed+nz*nz*w.pzz[id];
        double xx=point_d1(c,m.cx.data(),id,true),zz=point_d1(c,m.cz.data(),id,false);
        double xz=point_d1(c,m.cx.data(),id,false)+point_d1(c,m.cz.data(),id,true);
        nn+=nx*nx*xx+nx*nz*xz+nz*nz*zz;
        m.second[id]=layer.b[id]*m.second[id]+layer.a[id]*nn;
        double tt=nz*nz*(w.pxx[id]+xx)-nx*nz*(2*mixed+xz)+nx*nx*(w.pzz[id]+zz);
        m.tsecond[id]=layer.tb[id]*m.tsecond[id]+layer.ta[id]*tt;
    }
    double* next=w.p_next(); const double* prev=w.p_previous();
#pragma omp parallel for schedule(static)
    for (std::int64_t i=0;i<static_cast<std::int64_t>(c.nspace);++i) {
        double spatial=w.pxx[i]+w.pzz[i]+m.div[i]+m.second[i]+m.tsecond[i]
            +g.gx[i]*(w.px[i]+m.cx[i])+g.gz[i]*(w.pz[i]+m.cz[i]);
        next[i]=c.active[i] ? 2*p[i]-prev[i]+c.dt2*model.velocity_squared[i]*spatial : 0.;
    }
    auto id=static_cast<std::size_t>(c.source_id[shot]);
    next[id]+=c.dt2*model.velocity_squared[id]*c.source_scale[shot]*c.wavelet[it];
    w.advance();
}

#include "normal_adjoint.hpp"

#ifndef TOPOPML_NO_MAIN
int main(int argc,char** argv) {
    MpiContext mpi(argc,argv);
    try {
        Arguments args=parse_arguments(argc,argv);
#ifdef CANADIAN_SINGLE_SHOT
        if (args.mode!="generate-observed" || args.shot>=0)
            throw std::runtime_error("Single-shot executable supports only generate-observed");
#endif
        CaseData c(args.case_dir,args.mode);
#ifdef CANADIAN_SINGLE_SHOT
        if (c.nshots!=1 || fs::exists(c.root/"snapshot_config.txt"))
            throw std::runtime_error("Single-shot executable requires exactly one shot and no snapshots");
        std::cout<<"execution=single_process_openmp mpi_enabled=false omp_max_threads="
                 <<omp_get_max_threads()<<std::endl;
#endif
        const bool legacy=fs::exists(c.root/"legacy_boundary.txt");
        if (args.mode=="evaluate") {
            if (legacy) evaluate_case(c,args,mpi);
            else normal_evaluate(c,args,mpi);
            return 0;
        }
        if (args.mode=="forward-shot") {
            if (legacy) forward_one_shot(c,args,mpi);
            else if (mpi.rank==0) {
                if (args.shot<0 || args.shot>=c.nshots) throw std::runtime_error("Invalid shot index");
                auto rx=read_raw<double>(args.rx_path,c.nspace),rz=read_raw<double>(args.rz_path,c.nspace);
                EffectiveGradients g(c.inv_model,rx.data(),rz.data(),c.nspace);NormalLayer layer(c);
                ForwardWorkspace w(c.nspace);NormalMemory m(c.nspace);
                auto data=normal_forward_shot(c,g,layer,args.shot,w,m,nullptr);
                write_raw_atomic(args.output_file,data.data(),data.size());
            }
            return 0;
        }
        int snapshot_shot=-1, snapshot_every=0;
        if (fs::exists(c.root/"snapshot_config.txt")) {
            std::ifstream config(c.root/"snapshot_config.txt");
            if (!(config>>snapshot_shot>>snapshot_every) ||
                snapshot_shot<1 || snapshot_shot>c.nshots || snapshot_every<1)
                throw std::runtime_error("Invalid snapshot_config.txt");
            --snapshot_shot;
        }
        std::unique_ptr<NormalLayer> layer;
        if (!legacy) layer=std::make_unique<NormalLayer>(c);
        EffectiveGradients g(c.true_model,c.true_rx.data(),c.true_rz.data(),c.nspace);
        fs::path out=args.output_dir.empty()?c.root/"normal_observed":args.output_dir;
        fs::create_directories(out);
        for (int shot=mpi.rank;shot<c.nshots;shot+=mpi.size) {
            if (args.shot>=0 && args.shot!=shot) continue;
            fs::path destination=out/("shot_"+std::to_string(shot+1)+".f64");
            if (fs::exists(destination)) throw std::runtime_error("Refusing to overwrite "+destination.string());
            fs::path wavefield=c.root/"wavefield";
            if (shot==snapshot_shot) {
                fs::create_directories(wavefield);
                for (int it=snapshot_every;it<c.nt;it+=snapshot_every)
                    if (fs::exists(wavefield/("shot_"+std::to_string(shot+1)+"_step_"+std::to_string(it)+".f32")))
                        throw std::runtime_error("Refusing to overwrite existing wavefield snapshots");
            }
            ForwardWorkspace w(c.nspace);
            std::unique_ptr<NormalMemory> m;
            if (!legacy) m=std::make_unique<NormalMemory>(c.nspace);
            std::size_t nrec=c.receiver_count(shot),begin=c.receiver_begin(shot);
            std::vector<double> data(static_cast<std::size_t>(c.nt)*nrec);
            auto start=std::chrono::steady_clock::now();
            for (int it=0;it<c.nt;++it) {
                // Same time level as receiver samples: p(it * dt), BEFORE advance().
                if (shot==snapshot_shot && it>0 && it%snapshot_every==0) {
                    std::vector<float> snapshot(c.nspace);
                    for (std::size_t j=0;j<c.nspace;++j) {
                        if (!std::isfinite(w.p_current()[j]) || std::abs(w.p_current()[j])>1e12)
                            throw std::runtime_error("Unstable snapshot; no completed gather written.");
                        snapshot[j]=static_cast<float>(w.p_current()[j]);
                    }
                    write_raw_atomic(wavefield/("shot_"+std::to_string(shot+1)+"_step_"+std::to_string(it)+".f32"),
                                     snapshot.data(),snapshot.size());
                }
                for (std::size_t r=0;r<nrec;++r)
                    data[static_cast<std::size_t>(it)*nrec+r]=w.p_current()[c.receiver_id[begin+r]];
                if (legacy) forward_step(c,c.true_model,g.gx.data(),g.gz.data(),shot,it,w);
                else normal_step(c,c.true_model,g,*layer,shot,it,w,*m);
                if (it%1000==0 || it==c.nt-1) {
                    double maximum=0.; bool finite=true;
#pragma omp parallel for reduction(max:maximum) reduction(&&:finite)
                    for (std::int64_t i=0;i<static_cast<std::int64_t>(c.nspace);++i) {
                        finite=finite && std::isfinite(w.p_current()[i]);
                        maximum=std::max(maximum,std::abs(w.p_current()[i]));
                    }
                    if (!finite || maximum>1e12) {
                        auto j=std::max_element(w.p_current(),w.p_current()+c.nspace,
                            [](double a,double b){return std::abs(a)<std::abs(b);})-w.p_current();
                        std::cerr<<"maximum grid ix="<<j%c.nx<<" iz="<<j/c.nx<<" magnitude="<<maximum<<std::endl;
                        throw std::runtime_error("Unstable wavefield; no completed gather written.");
                    }
                    auto j=std::max_element(w.p_current(),w.p_current()+c.nspace,
                            [](double a,double b){return std::abs(a)<std::abs(b);})-w.p_current();
                    std::cout<<"shot="<<shot+1<<" step="<<it<<"/"<<c.nt
                             <<" max="<<maximum<<" seconds="
                             <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
                             <<" max_ix="<<j%c.nx<<" max_iz="<<j/c.nx
                             <<std::endl;
                }
            }
            write_raw_atomic(destination,data.data(),data.size());
        }
        mpi.barrier(); return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        mpi.abort_all(1);
        return 1;
    }
}
#endif
