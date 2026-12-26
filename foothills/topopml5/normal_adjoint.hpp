// Exact reverse of normal_step on the reachable state space: inactive memory
// entries are identically zero. All coefficients (including Vp/PML) are fixed;
// the only inversion parameters are Rx and Rz in gx=gx0-2*Rx, gz=gz0-2*Rz.
// Included after normal_step, with the legacy backend types already available.

struct NormalAdjoint {
    NormalMemory memory;
    Buffer<double> px, pz, xx, zz, cx, cz, hxx, hzz, cross, scratch;
    explicit NormalAdjoint(std::size_t n)
        : memory(n), px(n), pz(n), xx(n), zz(n), cx(n), cz(n),
          hxx(n), hzz(n), cross(n), scratch(n) {}
    void reset() {
        for (auto* b : {&memory.first,&memory.second,&memory.tfirst,&memory.tsecond})
            parallel_fill(b->data(),b->size(),0.);
    }
};

void normal_axis_transpose(const CaseData& c, const ModelData& model, bool x,
                           const double* first_bar, const double* second_bar,
                           AdjointWorkspace& a) {
    const auto& ids=x?model.active_cpml_x:model.active_cpml_z;
    const auto& ca=x?model.active_cpml_x_a:model.active_cpml_z_a;
    const auto& cb=x?model.active_cpml_x_b:model.active_cpml_z_b;
    auto& m1=x?a.adj_mem_px:a.adj_mem_pz;
    auto& m2=x?a.adj_mem_pxx:a.adj_mem_pzz;
    parallel_copy(a.temp2.data(),second_bar,c.nspace);
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(ids.size());++k) {
        auto id=ids[k];double total=second_bar[id]+m2[id];
        a.temp2[id]+=ca[k]*total;m2[id]=cb[k]*total;
    }
    if (x) derivative_d1_d2_x(c,a.temp2.data(),a.temp4.data(),a.temp3.data(),true);
    else derivative_d1_d2_z(c,a.temp2.data(),a.temp4.data(),a.temp3.data(),true);
    parallel_copy(a.temp2.data(),first_bar,c.nspace);
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(ids.size());++k) {
        auto id=ids[k];double total=m1[id]+first_bar[id]+a.temp4[id];
        a.temp2[id]+=ca[k]*total;m1[id]=cb[k]*total;
    }
    if (x) derivative_d1_x(c,a.temp2.data(),a.temp1.data(),true);
    else derivative_d1_z(c,a.temp2.data(),a.temp1.data(),true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id)
        a.adj_from_spatial[id]+=a.temp3[id]+a.temp1[id];
}

void normal_reverse_step(const CaseData& c,const ModelData& model,
                         const EffectiveGradients& g,const NormalLayer& layer,
                         AdjointWorkspace& a,NormalAdjoint& n) {
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) {
        double q=c.active[id]?a.adj_next[id]:0.;
        double s=c.dt2*model.velocity_squared[id]*q;
        a.adj_spatial[id]=s;a.adj_previous_out[id]=-q;a.adj_from_spatial[id]=0.;
        n.px[id]=g.gx[id]*s;n.pz[id]=g.gz[id]*s;
        n.xx[id]=s;n.zz[id]=s;n.cx[id]=g.gx[id]*s;n.cz[id]=g.gz[id]*s;
        n.hxx[id]=0.;n.hzz[id]=0.;n.cross[id]=0.;
    }
    // Reverse the normal/tangent second memories. The coefficients multiply
    // BEFORE the transposed derivatives, including spatially varying normals.
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(layer.ids.size());++k) {
        auto id=layer.ids[k];double nx=layer.nx[id],nz=layer.nz[id];
        double q=n.memory.second[id]+a.adj_spatial[id];
        double t=n.memory.tsecond[id]+a.adj_spatial[id];
        double u=layer.a[id]*q,v=layer.ta[id]*t;
        n.memory.second[id]=layer.b[id]*q;n.memory.tsecond[id]=layer.tb[id]*t;
        n.hxx[id]=nx*nx*u+nz*nz*v;n.hzz[id]=nz*nz*u+nx*nx*v;
        n.cross[id]=nx*nz*(u-v);
        n.xx[id]+=n.hxx[id];n.zz[id]+=n.hzz[id];
    }
    derivative_d1_x(c,a.adj_spatial.data(),n.scratch.data(),true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) n.cx[id]+=n.scratch[id];
    derivative_d1_z(c,a.adj_spatial.data(),n.scratch.data(),true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) n.cz[id]+=n.scratch[id];
    // point_d1 in the forward contraction has no IBM correction. Use the
    // transpose of THAT stencil, not an assumed symmetric Hessian.
    base_d1_x(c,n.hxx.data(),n.scratch.data(),true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) n.cx[id]+=n.scratch[id];
    base_d1_z(c,n.hzz.data(),n.scratch.data(),true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) n.cz[id]+=n.scratch[id];
    base_d1_z(c,n.cross.data(),n.scratch.data(),true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) n.cx[id]+=n.scratch[id];
    base_d1_x(c,n.cross.data(),n.scratch.data(),true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) {
        n.cz[id]+=n.scratch[id];n.pz[id]+=2*n.scratch[id];
    }
    // Reverse rotation and first-memory recurrences.
#pragma omp parallel for schedule(static)
    for (std::int64_t k=0;k<static_cast<std::int64_t>(layer.ids.size());++k) {
        auto id=layer.ids[k];double nx=layer.nx[id],nz=layer.nz[id];
        double u=n.memory.first[id]+nx*n.cx[id]+nz*n.cz[id];
        double v=n.memory.tfirst[id]-nz*n.cx[id]+nx*n.cz[id];
        n.px[id]+=nx*layer.a[id]*u-nz*layer.ta[id]*v;
        n.pz[id]+=nz*layer.a[id]*u+nx*layer.ta[id]*v;
        n.memory.first[id]=layer.b[id]*u;n.memory.tfirst[id]=layer.tb[id]*v;
    }
    normal_axis_transpose(c,model,true,n.px.data(),n.xx.data(),a);
    normal_axis_transpose(c,model,false,n.pz.data(),n.zz.data(),a);
#pragma omp parallel for schedule(static)
    for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id)
        a.adj_current_out[id]=(c.active[id]?a.adj_current[id]+2*a.adj_next[id]:0.)+a.adj_from_spatial[id];
}

struct NormalCheckpoints {
    CheckpointStore base;
    Buffer<double> extra;
    NormalCheckpoints(const CaseData& c):base(c.nspace,c.checkpoint_interval,c.nt),
        extra(static_cast<std::size_t>(base.count)*4*c.nspace) {}
    double* at(int j,int k) {return extra.data()+(static_cast<std::size_t>(j)*4+k)*base.nspace;}
    const double* at(int j,int k) const {return extra.data()+(static_cast<std::size_t>(j)*4+k)*base.nspace;}
    void save(int j,const ForwardWorkspace& w,const NormalMemory& m) {
        base.save(j,w);int k=0;
        for (const auto* b:{&m.first,&m.second,&m.tfirst,&m.tsecond})
            parallel_copy(at(j,k++),b->data(),base.nspace);
    }
    void load(int j,ForwardWorkspace& w,NormalMemory& m) const {
        base.load(j,w);int k=0;
        for (auto* b:{&m.first,&m.second,&m.tfirst,&m.tsecond})
            parallel_copy(b->data(),at(j,k++),base.nspace);
        // cx/cz are scratch, recomputed on active normal cells each step.
        parallel_fill(m.cx.data(),base.nspace,0.);parallel_fill(m.cz.data(),base.nspace,0.);
    }
};

std::vector<double> normal_forward_shot(const CaseData& c,const EffectiveGradients& g,
        const NormalLayer& layer,int shot,ForwardWorkspace& w,NormalMemory& m,NormalCheckpoints* cp) {
    w.reset();
    for (auto* b:{&m.first,&m.second,&m.tfirst,&m.tsecond,&m.cx,&m.cz}) parallel_fill(b->data(),c.nspace,0.);
    auto nr=c.receiver_count(shot),begin=c.receiver_begin(shot);
    std::vector<double> data(static_cast<std::size_t>(c.nt)*nr);
    for (int it=0;it<c.nt;++it) {
        if (cp && it%c.checkpoint_interval==0) cp->save(it/c.checkpoint_interval,w,m);
        for (std::size_t r=0;r<nr;++r) data[static_cast<std::size_t>(it)*nr+r]=w.p_current()[c.receiver_id[begin+r]];
        normal_step(c,c.inv_model,g,layer,shot,it,w,m);
    }
    return data;
}

template<typename T>
void normal_gradient(const CaseData& c,const EffectiveGradients& g,const NormalLayer& layer,
        int shot,const std::vector<double>& residual,const NormalCheckpoints& cp,
        ForwardWorkspace& w,NormalMemory& m,AdjointWorkspace& a,NormalAdjoint& n,
        double* gradx,double* gradz) {
    std::size_t block=static_cast<std::size_t>(std::min(c.checkpoint_interval,c.nt))*c.nspace;
    Buffer<T> dx(block),dz(block);a.reset();n.reset();
    auto nr=c.receiver_count(shot),begin=c.receiver_begin(shot);
    auto inject=[&](int it) {
        for (std::size_t r=0;r<nr;++r)
            a.adj_current[c.receiver_id[begin+r]]+=-c.dt*residual[static_cast<std::size_t>(it)*nr+r];
    };
    inject(c.nt-1);
    for (int j=cp.base.count-1;j>=0;--j) {
        int start=j*c.checkpoint_interval,stop=std::min(start+c.checkpoint_interval,c.nt);
        cp.load(j,w,m);
        for (int it=start;it<stop;++it) {
            normal_step(c,c.inv_model,g,layer,shot,it,w,m);
            std::size_t offset=static_cast<std::size_t>(it-start)*c.nspace;
#pragma omp parallel for schedule(static)
            for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) {
                dx[offset+id]=static_cast<T>(w.px[id]+m.cx[id]);
                dz[offset+id]=static_cast<T>(w.pz[id]+m.cz[id]);
            }
        }
        for (int it=stop-1;it>=start;--it) {
            normal_reverse_step(c,c.inv_model,g,layer,a,n);
            std::size_t offset=static_cast<std::size_t>(it-start)*c.nspace;
#pragma omp parallel for schedule(static)
            for (std::int64_t id=0;id<static_cast<std::int64_t>(c.nspace);++id) {
                gradx[id]+=-2*a.adj_spatial[id]*static_cast<double>(dx[offset+id]);
                gradz[id]+=-2*a.adj_spatial[id]*static_cast<double>(dz[offset+id]);
            }
            if (it>0) {
                std::swap(a.adj_current,a.adj_previous_out);std::swap(a.adj_next,a.adj_current_out);
                inject(it-1);
            }
        }
    }
}

void normal_evaluate(const CaseData& c,const Arguments& args,const MpiContext& mpi) {
    auto start=std::chrono::steady_clock::now();
    const SurveyTimeFilter time_filter(c,args,false);
    auto rx=read_raw<double>(args.rx_path,c.nspace),rz=read_raw<double>(args.rz_path,c.nspace);
    EffectiveGradients g(c.inv_model,rx.data(),rz.data(),c.nspace);NormalLayer layer(c);
    ForwardWorkspace w(c.nspace);NormalMemory m(c.nspace);
    AdjointWorkspace a(c.nspace);NormalAdjoint n(c.nspace);NormalCheckpoints cp(c);
    Buffer<double> gx(c.nspace),gz(c.nspace);parallel_fill(gx.data(),c.nspace,0.);parallel_fill(gz.data(),c.nspace,0.);
    double objective=0.,data_norm=0.;
    double raw_objective=0.,raw_data_norm=0.;
    double raw_unweighted_objective=0.,raw_unweighted_data_norm=0.;
    for (int shot=mpi.rank;shot<c.nshots;shot+=mpi.size) {
        auto r=normal_forward_shot(c,g,layer,shot,w,m,&cp);
        auto obs=load_observed_shot(c,shot);std::vector<double> weights;
        if (c.has_data_weights) weights=load_data_weight_shot(c,shot);
        if (time_filter.enabled()) {
            const auto stats=time_filter.misfit(shot,r,obs,weights);
            objective+=stats.objective;data_norm+=stats.data_norm;
            raw_objective+=stats.raw_objective;raw_data_norm+=stats.raw_data_norm;
            raw_unweighted_objective+=stats.raw_unweighted_objective;
            raw_unweighted_data_norm+=stats.raw_unweighted_data_norm;
        } else {
            // Preserve the legacy unfiltered accumulation and adjoint source.
            for (std::size_t i=0;i<r.size();++i) {
                double raw=obs[i]-r[i],wt=c.has_data_weights?weights[i]:1.;
                if (!std::isfinite(raw)) throw std::runtime_error("Nonfinite synthetic/residual");
                objective+=.5*c.dt*wt*wt*raw*raw;data_norm+=c.dt*wt*wt*obs[i]*obs[i];
                raw_unweighted_objective+=.5*c.dt*raw*raw;
                raw_unweighted_data_norm+=c.dt*obs[i]*obs[i];
                r[i]=wt*wt*raw;
            }
        }
        if (c.derivative_float_bytes==8) normal_gradient<double>(c,g,layer,shot,r,cp,w,m,a,n,gx.data(),gz.data());
        else normal_gradient<float>(c,g,layer,shot,r,cp,w,m,a,n,gx.data(),gz.data());
        std::cout<<"[normal adjoint rank "<<mpi.rank<<"] shot="<<shot+1<<" complete\n"<<std::flush;
    }
    double total=mpi.reduce_sum(objective),dn=mpi.reduce_sum(data_norm);
    const double raw_total=time_filter.enabled()?mpi.reduce_sum(raw_objective):total;
    const double raw_dn=time_filter.enabled()?mpi.reduce_sum(raw_data_norm):dn;
    const double raw_unweighted_total=mpi.reduce_sum(raw_unweighted_objective);
    const double raw_unweighted_dn=mpi.reduce_sum(raw_unweighted_data_norm);
    Buffer<double> globalx,globalz;
    if (mpi.rank==0) {globalx.allocate(c.nspace);globalz.allocate(c.nspace);}
    mpi.reduce_sum_array(gx.data(),mpi.rank==0?globalx.data():nullptr,c.nspace);
    mpi.reduce_sum_array(gz.data(),mpi.rank==0?globalz.data():nullptr,c.nspace);
    if (mpi.rank==0) {
        if (!std::isfinite(total) || !std::isfinite(dn)) throw std::runtime_error("Nonfinite objective/data norm");
        for (std::size_t id=0;id<c.nspace;++id)
            if (!std::isfinite(globalx[id]) || !std::isfinite(globalz[id])) throw std::runtime_error("Nonfinite gradient");
        fs::create_directories(args.output_dir);
        write_raw_atomic(args.output_dir/"grad_rx.f64",globalx.data(),c.nspace);
        write_raw_atomic(args.output_dir/"grad_rz.f64",globalz.data(),c.nspace);
        std::ostringstream s;s<<std::setprecision(17)<<"{\"objective\":"<<total
            <<",\"residual_norm\":"<<2*total<<",\"data_norm\":"<<dn
            <<",\"raw_objective\":"<<raw_total<<",\"raw_data_norm\":"<<raw_dn
            <<",\"raw_unweighted_objective\":"<<raw_unweighted_total
            <<",\"raw_unweighted_data_norm\":"<<raw_unweighted_dn
            <<",\"time_filter\":"<<time_filter.json()
            <<",\"wall_seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
            <<",\"mpi_ranks\":"<<mpi.size<<",\"omp_threads\":"<<omp_get_max_threads()
            <<",\"checkpoint_interval\":"<<c.checkpoint_interval<<",\"derivative_float_bytes\":"<<c.derivative_float_bytes
            <<",\"boundary\":\"local-normal CFS-MPML exact discrete transpose\"}\n";
        write_text_atomic(args.output_dir/"stats.json",s.str());write_text_atomic(args.output_dir/"COMPLETE","ok\n");
    }
}
