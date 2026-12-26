"""Continuous-polyline distance and local-normal CFS-CPML coefficients.

Local-normal derivative projection follows the irregular-PML approach, not
an x-dependent scalar sponge. Discrete matching/curvature errors are measured
by the validation suite; exact zero reflection is not assumed.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree


def normal_geometry(x, z, surface, thickness, dt, vmax, reflection=1e-6,
                    alpha_max=np.pi*10, power=3,tangent_ratio=0.,side_taper_cells=0):
    x,z,surface=map(lambda a:np.asarray(a,dtype=float),(x,z,surface))
    if (surface.shape!=x.shape or len(x)<2 or np.any(np.diff(x)<=0)
        or np.any(np.diff(z)<=0) or not np.all(np.isfinite(surface))):
        raise ValueError('invalid layer geometry')
    if not all(np.isfinite(v) for v in [thickness,dt,vmax,reflection,alpha_max,tangent_ratio]):
        raise ValueError('layer parameters must be finite')
    if thickness<=0 or dt<=0 or vmax<=0 or not 0<reflection<1 or alpha_max<0 or not 0<=tangent_ratio<=1:
        raise ValueError('invalid CPML parameter range')
    shape=(len(z),len(x))
    distance=np.zeros(shape); nx=np.zeros(shape); nz=-np.ones(shape)
    outside=z[:,None]<surface[None,:]
    iz,ix=np.where(outside)
    # Project onto continuous segments, not onto stair-stepped mask nodes.
    start=np.column_stack((x[:-1],surface[:-1]))
    delta=np.column_stack((np.diff(x),np.diff(surface)))
    lengths=np.linalg.norm(delta,axis=1)
    mid=start+delta/2
    tree=cKDTree(mid)
    for begin in range(0,len(ix),10000):
        zz,xx=iz[begin:begin+10000],ix[begin:begin+10000]
        points=np.column_stack((x[xx],z[zz]))
        k=min(16,len(start))
        while True:
            md,indices=tree.query(points,k=k)
            if k==1: md=md[:,None]; indices=indices[:,None]
            ds=delta[indices]
            frac=np.sum((points[:,None,:]-start[indices])*ds,axis=2)/lengths[indices]**2
            nearest=start[indices]+np.clip(frac,0,1)[:,:,None]*ds
            vectors=points[:,None,:]-nearest
            sq=np.sum(vectors*vectors,axis=2)
            chosen=np.argmin(sq,axis=1)
            dist=np.sqrt(sq[np.arange(len(points)),chosen])
            # A segment not in the candidate list cannot be closer if its
            # midpoint distance minus half the longest segment exceeds dist.
            if k==len(start) or np.all(md[:,-1]-lengths.max()/2>=dist): break
            k=min(k*2,len(start))
        vec=vectors[np.arange(len(points)),chosen]
        distance[zz,xx]=dist
        nx[zz,xx]=vec[:,0]/np.maximum(dist,1e-15)
        nz[zz,xx]=vec[:,1]/np.maximum(dist,1e-15)
    # Beyond the ramp, continue absorption to the outer rectangular truncation.
    ratio=np.minimum(distance/thickness,1.)
    sigma_max=-(power+1)*vmax*np.log(reflection)/(2*thickness)
    sigma=sigma_max*ratio**power
    alpha=alpha_max*(1-ratio)
    b=np.exp(-(sigma+alpha)*dt)
    a=np.divide(sigma*np.expm1(-(sigma+alpha)*dt),sigma+alpha,
                out=np.zeros(shape),where=(sigma+alpha)>0)
    a[~outside]=0.; b[~outside]=1.
    tsigma=tangent_ratio*sigma
    if side_taper_cells:
        # Turn auxiliary tangential damping off BEFORE the independent side
        # CPML. This avoids applying two incomplete same-axis stretches in
        # the corner. The normal layer stays active through the corners.
        j=np.arange(len(x));n=side_taper_cells
        ramp=np.clip(np.minimum((j-n)/n,(len(x)-1-n-j)/n),0,1)
        ramp=ramp*ramp*(3-2*ramp)
        tsigma=tsigma*ramp[None,:]
    tb=np.exp(-(tsigma+alpha)*dt)
    ta=np.divide(tsigma*np.expm1(-(tsigma+alpha)*dt),tsigma+alpha,
                 out=np.zeros(shape),where=(tsigma+alpha)>0)
    ta[~outside]=0.;tb[~outside]=1.
    assert np.all(a[~outside]==0)
    return dict(normal_x=nx,normal_z=nz,normal_a=a,normal_b=b,tangent_a=ta,tangent_b=tb,
                distance_m=distance,sigma=sigma,outside=outside)
