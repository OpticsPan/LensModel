"""Frozen Table 3 v1 numerical evaluation kernel, independent of the candidate-selection code.
Optical inputs are native Zemax data. Offline and online controllers consume signed physical commands.
"""
from pathlib import Path
from math import comb
import json
import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import minimize, lsq_linear

HERE = Path(__file__).resolve().parent
INPUT = HERE / "kernel_inputs"
NATIVE_INPUT = INPUT / "s37.npz"
WAVE0 = WAVELENGTH = 248.338
NA = .8
SEED = 6788387
GATES = METRICS = ("NCE","IPD","RMS","AST")
CONFIG = json.loads((INPUT/"selection_config.json").read_text(encoding="utf-8-sig"))
DRIFT_CONFIG = json.loads((INPUT/"drift_config.json").read_text(encoding="utf-8-sig"))
DRIFT_SEED = int(DRIFT_CONFIG["seed"])
LIMITS = SPECS = np.array([CONFIG["limits_nm"][name] for name in GATES])
STROKE = STROKES = CONFIG["absolute_strokes"]
ACTUATOR_LIMITS = np.array([STROKES["RS_Z_um"], *[STROKES["lens_Z_um"]]*4,
                            STROKES["wavelength_pm"], STROKES["WS_Z_um"]],dtype=float)
if not np.isfinite(ACTUATOR_LIMITS).all() or np.any(ACTUATOR_LIMITS<=0):
    raise ValueError("Configure positive finite physical actuator limits")


X,Y=np.meshgrid(np.linspace(-1,1,13),np.linspace(-1,1,7))
x,y=X.ravel(),Y.ravel()
P=np.column_stack([np.ones(91),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3])
PROJ=np.linalg.pinv(P)


DELIVERY_KEYS = ("NCE_max_nm", "IPD_nm", "RMS_max_nm", "AST_nm")
NA = .8
RIG = np.column_stack((np.r_[np.ones(91), np.zeros(91)], np.r_[np.zeros(91), np.ones(91)],
                       np.r_[-3*Y.ravel(), 13*X.ravel()]))
RIG_INV = np.linalg.pinv(RIG)


GAPS = (2.41,4.98,27.57,26.90,32.33,.75,.75,.75,.75,3.40,39.39,24.44,
        40.57,13.77,.75,.75,7.60,.75,37.38,.84,.75,2.59,8.14,.90)
DIAM = (126.26,127.74,122.69,116.59,138.29,168.77,198.98,224.19,221.24,198.94,
        170.72,145.88,136.55,169.31,199.44,241.07,258.13,261.73,260.74,263.64,
        238.00,200.32,173.86,159.05,64.35)


def align_d(d):
    """Subtract WS X/Y translations and first-order Rz on the wafer grid."""
    stacked = np.concatenate((d[:, 0], d[:, 1]), axis=0)
    residual = stacked-RIG@(RIG_INV@stacked)
    return np.stack((residual[:91], residual[91:]), axis=1)


def evaluate(reading, *, allow_wafer_registration=False, reference_dxdy_nm=None):
    """Keep all residual modes. Optionally remove the approved WS-X/Y/Rz alignment.

    The reading must use the nominal-field OPD reference on the actual wafer pose.
    The input field RMS must already have been reconstructed on that state's
    effective pupil from Fringe Z5–Z37, with its mean removed.
    """
    c = np.asarray(reading["coeff_wave"], dtype=float)
    r = np.asarray(reading["wavefront_rms_nm"], dtype=float)
    if c.shape != (91, 37) or r.shape != (91,) or not np.isfinite(c).all() or not np.isfinite(r).all():
        raise ValueError("Expected finite Fringe Z1–Z37 and 91 effective-pupil RMS values.")
    if not np.array_equal(reading["field_index"], np.arange(1, 92)):
        raise ValueError("Expected F01-F91 in wafer grid order.")
    wave = float(reading["wave_nm"])
    if not np.isfinite(wave) or wave <= 0 or np.any(r < 0):
        raise ValueError("Expected a positive wavelength and nonnegative RMS.")
    d = -(wave/NA)*c[:, 1:3]
    if reference_dxdy_nm is not None:
        ref = np.asarray(reference_dxdy_nm, dtype=float)
        if ref.shape != d.shape or not np.isfinite(ref).all():
            raise ValueError("Expected a finite two-dimensional reference displacement at each field.")
        d = d-ref
    rigid = None
    if allow_wafer_registration:
        stacked = np.r_[d[:, 0], d[:, 1]]
        rigid = RIG_INV @ stacked  # tx_nm, ty_nm, rz_urad
        d = align_d(d)
    mag = np.linalg.norm(d, axis=1)

    k = 4*wave/NA**2
    mid = -k*c[:, 3]
    signed_ast = k*c[:, 4]
    hv = np.column_stack((mid+signed_ast/2, mid-signed_ast/2))
    low = np.unravel_index(np.argmin(hv), hv.shape)
    high = np.unravel_index(np.argmax(hv), hv.shape)
    ts = np.ptp(hv)
    ast = np.max(abs(signed_ast))
    tfd_same_k = np.ptp(mid)
    assert ts+1e-8 >= max(tfd_same_k, ast)
    field = lambda j: f"F{j+1:02d}"
    return dict(NCE_max_nm=float(mag.max()), IPD_nm=float(ts), RMS_max_nm=float(r.max()), AST_nm=float(ast),
                NCE_vector_rms_nm=float(np.sqrt(np.mean(mag**2))), RMS_field_quadratic_nm=float(np.sqrt(np.mean(r**2))),
                TFD_Z4_same_K_nm=float(tfd_same_k), TFD_Z4_v5_nm=float(np.ptp(c[:,3])*2*wave/(1-np.sqrt(1-NA**2))),
                common_follow_midrange_nm=float((hv.min()+hv.max())/2),
                IPD_low=f"{field(low[0])}-{'HV'[low[1]]}", IPD_high=f"{field(high[0])}-{'HV'[high[1]]}",
                NCE_field=field(int(mag.argmax())), AST_field=field(int(abs(signed_ast).argmax())),
                RMS_field=field(int(r.argmax())), registration=rigid, dxy_nm=d, hv_nm=hv)


def assess_delivery(result, spec_nm):
    """Require four independent physical acceptance limits to declare a pass."""
    limit = np.array([spec_nm[key] for key in DELIVERY_KEYS], dtype=float)
    if set(spec_nm) != set(DELIVERY_KEYS) or not np.isfinite(limit).all() or np.any(limit <= 0):
        raise ValueError("Supply exactly four positive physical upper limits in nm.")
    values = np.array([result[key] for key in DELIVERY_KEYS], dtype=float)
    ratio = values/limit
    return dict(passed=bool(np.all(ratio <= 1)), ratios=dict(zip(DELIVERY_KEYS, ratio)),
                limiting_metric=DELIVERY_KEYS[int(ratio.argmax())])


def fringe_basis(x, y):
    r, angle = np.hypot(x, y), np.arctan2(y, x)
    ids = [(2*k-m, m) for k in range(6) for m in range(k,-1,-1)] + [(12,0)]
    terms = []
    for n,m in ids:
        p = sum((-1)**j * comb(n-j,j) * comb(n-2*j,(n-m)//2-j) * r**(n-2*j)
                for j in range((n-m)//2+1))
        if m:
            terms.extend([p*np.cos(m*angle),p*np.sin(m*angle)])
        else:
            terms.append(p)
    assert len(terms)==37
    return np.array(terms).T


def rebuild_pupil_factors():
    # Use centered Fringe functions on the nominal field-specific pupil. All
    # common pixels are integrated once, leaving only edge pixels for the loop.
    with np.load(INPUT/"effective_pupil_masks.npz") as archive:
        masks = np.array([np.unpackbits(archive[f"F{i:02d}"]).astype(bool)
                          for i in range(1, 91+1)])
    side = int(np.sqrt(masks.shape[1]))
    axis = (np.arange(side)-side//2)/(side//2-1)
    x, y = np.meshgrid(axis, axis)
    b = fringe_basis(x.ravel(), y.ravel())[:, 4:37]
    common = masks.all(axis=0)
    base = b[common]
    u0, g0 = base.sum(axis=0), base.T @ base
    factors = []
    for mask in masks:
        edge = b[mask & ~common]
        mean = (u0 + edge.sum(axis=0))/mask.sum()
        gram = (g0 + edge.T @ edge)/mask.sum()-np.outer(mean, mean)
        factors.append(np.linalg.cholesky(gram).T)
    return np.array(factors)


def old_draw(sample):
    """The v5 correlated model draws untruncated independent standard normals."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, sample]))
    mechanical = np.zeros((27, 5))
    mechanical[1:26] = 3 * rng.normal(size=(25, 5))
    opd = np.zeros(37)
    modes = [(2*k-m, m) for k in range(5) for m in range(k,-1,-1)
             for _ in range(2 if m else 1)]
    divisions = np.sqrt([(n+1)*(2 if m else 1) for n,m in modes])
    opd[9:25] = .004 * WAVE0 * divisions[9:25] / 4 * rng.normal(size=16)
    return mechanical, opd


def draw(sample):
    m, opd = old_draw(int(sample))
    m[:,:3] *= CONFIG["assembly_sigma"]["shift_um"]/3
    m[:,3:] *= CONFIG["assembly_sigma"]["tilt_urad"]/3
    return m, opd*(CONFIG["surface_equivalent_wave_rms"]/.004)


def limits(z,xy):
    return np.r_[STROKE["RS_Z_um"],np.full(len(z),STROKE["lens_Z_um"]),
                 np.full(2*len(xy),STROKE["lens_XY_radius_um"]),STROKE["WS_Z_um"],STROKE["wavelength_pm"]]


def stroke(u,z,xy):
    frac = np.abs(u / limits(z,xy))
    j = 1+len(z)
    return np.column_stack((frac[:,:j],np.linalg.norm(frac[:,j:-2].reshape(len(u),len(xy),2),axis=2),frac[:,-2:]))


def feasible(z,xy):
    if len(set(z))!=len(z) or len(set(xy))!=len(xy) or set(z)&set(xy):
        return False
    if any(i not in range(1,18) for i in z) or any(i not in range(1,24) for i in xy):
        return False
    if any(DIAM[i-1]>260 for i in (*z,*xy)):
        return False
    union=set(z)|set(xy)
    for i in union:
        if i+1 in union and GAPS[i-1] < (15 if i in z and i+1 in z else 5):
            return False
    return True


class Base:
    def cfg_for(self,zs,xys):
        z,xy=np.asarray(zs,dtype=int),np.asarray(xys,dtype=int)
        xy_cols=np.column_stack((5*xy,5*xy+1)).ravel()
        cols=np.r_[2,5*z+2,xy_cols,132,135]
        names=["RS-Z",*(f"L{i}-Z" for i in z),*(f"L{i}-{j}" for i in xy for j in ("X","Y")),"WS-Z","lambda"]
        u=np.r_[200.,np.full(len(z),150.),np.full(2*len(xy),100.),100.,100.]
        return cols,u,np.arange(1+len(z),len(cols)-2).reshape(-1,2),names

    def project(self,c):
        return (self.sc[0]*align_d(c[:,1:3]),
                self.sc[1]*np.r_[-c[:,3]+c[:,4]/2,-c[:,3]-c[:,4]/2],
                self.sc[2]*(self.G@c[:,4:,None])[:,:,0],self.sc[3]*c[:,4])


def measures(proj):
    d,h,w,a=proj
    return np.array([np.linalg.norm(d,axis=1).max(),np.ptp(h),
                     np.linalg.norm(w,axis=1).max(),np.max(abs(a))])


class Bounded:
    """Convex minimum of the largest simultaneous spec utilization at fixed linearization."""
    def __init__(self, model,zs,xys,*,follow=True):
        self.model=model
        self.cols,self.stroke,self.disk,self.names=model.cfg_for(zs,xys)
        self.nz=len(zs)
        self.d=model.fullD[:,:,self.cols]*self.stroke
        self.h=model.fullH[:,self.cols]*self.stroke
        self.w=model.fullW[:,:,self.cols]*self.stroke
        self.a=model.fullA[:,self.cols]*self.stroke
        self.f = (PROJ[0]@model.s[:,3,self.cols])*self.stroke
        self.eff=np.vstack((self.d.reshape(-1,len(self.cols)),self.h-self.h.mean(axis=0),
                            self.w.reshape(-1,len(self.cols)),self.a))
        self.follow=follow
        self.space=self.whiten(self.f if follow else None)
        self.at_ws_limit=self.whiten(np.eye(len(self.cols))[-2]) if follow else self.space

    def whiten(self,row):
        b=np.eye(len(self.cols)) if row is None else null_space(row[None])
        _,s,vh=np.linalg.svd(self.eff@b,full_matrices=False)
        return (b@vh.T)/np.maximum(s,s[0]*3e-7)

    def max_stroke(self,x):
        t=max(np.max(abs(x)),np.max(np.linalg.norm(x[self.disk],axis=1),initial=0.))
        return float(t)

    def clip(self,x):
        x=np.clip(x,-1,1)
        x[self.disk]/=np.maximum(1.,np.linalg.norm(x[self.disk],axis=1))[:,None]
        return x

    def solve(self, state, prior=None, *, warm=None, iters=125):
        old=np.zeros(len(self.cols)) if prior is None else np.asarray(prior)/self.stroke
        c=state-self.model.s[:,:,self.cols]@(old*self.stroke)
        anchor=np.zeros(len(self.cols))
        if self.follow:
            anchor[-2]=np.clip(-(PROJ[0]@c[:,3])/self.f[-2],-1.,1.)
        b=self.space if abs(anchor[-2])<1 else self.at_ws_limit
        n=b.shape[1]
        dk,hk,wk,ak=self.d@b,self.h@b,self.w@b,self.a@b
        d,h,w,a=self.model.project(c)
        d,h,w,a=d+self.d@anchor,h+self.h@anchor,w+self.w@anchor,a+self.a@anchor
        e=self.eff@b
        rhs=np.r_[d.ravel(),h-h.mean(),w.ravel(),a]
        v0=np.linalg.lstsq(e,-rhs,rcond=1e-10)[0]
        if warm is not None:
            v0=np.linalg.lstsq(b,np.asarray(warm)/self.stroke-anchor,rcond=1e-10)[0]
        shift=b@v0
        for factor in (1.,.5,.25,0.):
            if self.max_stroke(anchor+factor*shift)<=1.+1e-12:
                v0*=factor
                break
        def get(v):
            return d+dk@v,h+hk@v,w+wk@v,a+ak@v
        stats=get(v0)
        h0=stats[1]
        start=np.r_[v0,measures(stats).max()+1e-9,(h0.max()+h0.min())/2]
        boxj=np.vstack((-b,b))
        size_tr=2*len(self.cols)+len(self.disk)
        eta_j=np.r_[np.zeros(size_tr),np.ones(182),np.full(364,.5),np.ones(182)]
        mid_j=np.r_[np.zeros(size_tr+182),np.ones(182),-np.ones(182),np.zeros(182)]
        go=np.r_[np.zeros(n),1.,0.]

        def both(q):
            v,eta,mid=q[:n],q[n],q[n+1]
            x=anchor+b@v
            xy=x[self.disk]
            dd,hh,ww,aa=get(v)
            hh=hh-mid
            dn=np.linalg.norm(dd,axis=1)
            wn=np.linalg.norm(ww,axis=1)
            values=np.r_[1-x,1+x,1-(xy**2).sum(axis=1),eta-dn,eta-wn,eta/2-hh,eta/2+hh,eta-aa,eta+aa]
            jd=-np.einsum("fi,fij->fj",dd,dk)/np.maximum(dn[:,None],1e-15)
            jw=-np.einsum("fi,fij->fj",ww,wk)/np.maximum(wn[:,None],1e-15)
            jv=np.vstack((boxj,-2*np.einsum("pi,pij->pj",xy,b[self.disk]),jd,jw,-hk,hk,-ak,ak))
            return values,np.column_stack((jv,eta_j,mid_j))

        last=None
        cached=None
        def cached_both(q):
            nonlocal last,cached
            if last is None or not np.array_equal(last,q):
                last=q.copy()
                cached=both(q)
            return cached

        r=minimize(lambda q:q[n],start,jac=lambda q:go,method="SLSQP",
                   constraints=[dict(type="ineq",fun=lambda q:cached_both(q)[0],
                                     jac=lambda q:cached_both(q)[1])],
                   options=dict(ftol=2e-8,maxiter=iters))
        q=r.x if np.isfinite(r.x).all() and cached_both(r.x)[0].min()>=-2e-5 else start
        x=self.clip(anchor+b@q[:n])
        u=x*self.stroke
        ratio=measures(self.model.project(c+self.model.s[:,:,self.cols]@u))*(1+u[-1]/(1000*WAVE0))
        return u, ratio, bool(r.success)


class Model(Base):
    def cfg_for(self,zs,xys):
        cols,_,disk,names=super().cfg_for(zs,xys)
        return cols,limits(zs,xys),disk,names

    def __init__(self):
        with np.load(NATIVE_INPUT) as a:
            self.s,self.fp=a["S"].copy(),a["fp"].copy()
        self.n_input=37
        assert self.s.shape==(91,37,136) and self.fp.shape==(91,37)
        assert np.isfinite(self.s).all() and np.isfinite(self.fp).all()
        with np.load(INPUT/"pupil_factors.npz") as a:
            self.G=a["G"].copy()
        self.sc=np.array([WAVE0/.8,4*WAVE0/.8**2,WAVE0,4*WAVE0/.8**2])/LIMITS
        self.fullD=self.sc[0]*align_d(self.s[:,1:3])
        self.fullH=self.sc[1]*np.vstack((-self.s[:,3]+self.s[:,4]/2,-self.s[:,3]-self.s[:,4]/2))
        self.fullW=self.sc[2]*(self.G@self.s[:,4:])
        self.fullA=self.sc[3]*self.s[:,4]
        self.focus=PROJ[0]@self.s[:,3]
        self.s_follow=self.s-self.s[:,:,132,None]*self.focus/self.focus[132]
        self.design=self.features(self.s_follow)
        self.cal=np.array([PROJ[t]@self.s_follow[:,j] for j,t in
                           [(1,1),(3,3),(1,6),(4,3),(6,1),(8,0),
                            (6,0),(3,1),(1,3),(7,0),(3,2),(2,5)]])
        self.cal/=np.maximum(np.linalg.norm(self.cal,axis=1,keepdims=True),1e-16)
        self.z_pool=tuple(range(1,18))
        self.xy_pool=tuple(i for i in range(1,24) if DIAM[i-1]<=260)

    def initial(self,ids):
        poses,opd=zip(*(draw(i) for i in ids))
        m=np.array(poses)[:,1:26].reshape(len(ids),125)
        result=(self.s[:,:,5:130].reshape(-1,125)@m.T).reshape(91,37,-1)
        return np.moveaxis(self.fp[:,:,None]+result+np.asarray(opd).T[None,:,:]/WAVE0,-1,0)

    def features(self,c):
        n=c.shape[-1]
        d=self.sc[0]*align_d(c[:,1:3])
        mid=-c[:,3]+c[:,3].mean(axis=0)
        h=2*self.sc[1]*np.vstack((mid+c[:,4]/2,mid-c[:,4]/2))
        w=self.sc[2]*(self.G@c[:,4:])
        return np.vstack((d.reshape(-1,n),h,w.reshape(-1,n),self.sc[3]*c[:,4]))

    def grade(self,batch,pm):
        c=np.moveaxis(batch,0,-1)
        d=self.sc[0]*align_d(c[:,1:3])
        h=self.sc[1]*np.vstack((-c[:,3]+c[:,4]/2,-c[:,3]-c[:,4]/2))
        w=self.sc[2]*(self.G@c[:,4:])
        a=self.sc[3]*c[:,4]
        return np.array([np.linalg.norm(d,axis=1).max(axis=0),np.ptp(h,axis=0),
                         np.linalg.norm(w,axis=1).max(axis=0),np.abs(a).max(axis=0)]).T*(1+pm[:,None]/(1000*WAVE0))

    def ranks(self,z,xy):
        axial=[2,135,*(5*i+2 for i in z)]
        axes=(self.cal[:6,axial]*[STROKE["RS_Z_um"],STROKE["wavelength_pm"],*([STROKE["lens_Z_um"]]*len(z))],
              self.cal[6:9,5*np.array(xy,dtype=int)]*STROKE["lens_XY_radius_um"],
              self.cal[9:,5*np.array(xy,dtype=int)+1]*STROKE["lens_XY_radius_um"])
        sv=[np.linalg.svd(a,compute_uv=False) for a in axes]
        return tuple(int((s>s[0]*1e-8).sum()) if s.size and s[0] else 0 for s in sv)

    def prep(self,batch):
        focus=PROJ[0]@np.moveaxis(batch[:, :,3],0,-1)
        ws=-focus/self.focus[132]
        return self.features(np.moveaxis(batch,0,-1)+self.s[:,:,132,None]*ws),ws

    def control(self,batch,z,xy,*,cached=None,rescue=True):
        if not feasible(z,xy) or self.ranks(z,xy)!=(6,3,3):
            raise ValueError("Infeasible mechanical combination or deficient IQ rank")
        cols,travel,disk,_=self.cfg_for(z,xy)
        free=np.r_[np.arange(len(cols)-2),len(cols)-1]
        fcols=cols[free]
        effective=self.design[:,fcols]*travel[free]
        b,ws0=self.prep(batch) if cached is None else cached
        # Penalize actuator fraction mildly. Solved in SVD coordinates, with WS explicitly following Z4_0.
        U,s,Vt=np.linalg.svd(effective,full_matrices=False)
        frac= -(Vt.T*(s/(s**2+1.0))) @ (U.T@b)
        n=len(batch)
        u=np.zeros((n,len(cols)))
        u[:,free]=frac.T*travel[free]
        ws_delta=-(u[:,free]@self.focus[fcols])/self.focus[132]
        u[:,-2]=ws0+ws_delta
        # Move from feasible WS-only anchor toward the LS solution up to first box/disk boundary.
        base=np.zeros_like(u)
        base[:,-2]=np.clip(ws0,-travel[-2],travel[-2])
        delta=u-base
        maximum=stroke(u,z,xy).max(axis=1)
        scale=np.ones(n)
        for j in np.flatnonzero(maximum>1):
            box=np.r_[np.arange(1+len(z)),len(cols)-2,len(cols)-1]
            step=delta[j,box]
            b0=base[j,box]
            finite=abs(step)>1e-14
            candidates=(np.sign(step[finite])*travel[box][finite]-b0[finite])/step[finite]
            disk_norm=np.linalg.norm(delta[j,disk],axis=1)
            scale[j]=min(1.,np.min(candidates,initial=1.),STROKE["lens_XY_radius_um"]/max(disk_norm.max(initial=0),1e-14))
        u=base+delta*scale[:,None]
        k=self.s[:,:,cols].reshape(91*37,-1)
        post=batch+(k@u.T).T.reshape(n,91,37)
        ratios=self.grade(post,u[:,-1])
        failed=np.flatnonzero(ratios.max(axis=1)>1)
        if rescue and failed.size:
            solver=Bounded(self,z,xy)
            for j in failed:
                candidate,new,ok=solver.solve(batch[j],warm=u[j],iters=65)
                if new.max()<ratios[j].max() and solver.max_stroke(candidate/travel)<=1+1e-9:
                    u[j]=candidate
                    post[j]=batch[j]+(k@candidate).reshape(91,37)
                    ratios[j]=self.grade(post[j:j+1],u[j:j+1,-1])[0]
        assert stroke(u,z,xy).max()<=1+1e-8
        return u,post,ratios*LIMITS


def drift(ids):
    """Seven independent Gaussian draws, shared by all architectures by sample ID."""
    g = np.array([np.random.default_rng(np.random.SeedSequence([DRIFT_SEED, int(i)]))
                  .standard_normal(7) for i in ids])
    ds = WAVELENGTH / NA
    focus_scale = 4*WAVELENGTH/NA**2
    sigma = DRIFT_CONFIG["sigma"]
    a = g*np.array([sigma["common_focus_nm"]/focus_scale,
                    sigma["radial_field_curvature_edge_nm"]/focus_scale,
                    sigma["linear_magnification_edge_displacement_nm"]/ds,
                    sigma["cubic_distortion_edge_displacement_nm"]/ds,
                    sigma["z5_astigmatism_coefficient_opd_nm"]/WAVELENGTH,
                    sigma["z7_coma_coefficient_opd_nm"]/WAVELENGTH,
                    sigma["z9_center_coefficient_opd_nm"]/WAVELENGTH])
    z0, fc, mx, d3, ac, coma, sph = a.T[:, :, None]
    x = X.ravel()
    y = Y.ravel() * 3/13
    r2 = x*x + y*y
    c = np.zeros((len(ids), 91, 37))
    c[:,:,1] = (mx+d3*r2)*x
    c[:,:,2] = (mx+d3*r2)*y
    c[:,:,3] = z0+fc*r2
    c[:,:,4] = ac*(x*x-y*y)
    c[:,:,5] = 2*ac*x*y
    c[:,:,6] = coma*x
    c[:,:,7] = coma*y
    c[:,:,8] = sph*(1+.15*r2)
    c[:,:,15] = .25*sph
    return c


def features(c, G, specs):
    """Build normalized least-squares rows; these same rows recover four physical metrics."""
    d = c[:,:,1:3].copy()
    ds = np.concatenate((d[:,:,0],d[:,:,1]),axis=1)
    ds -= (ds @ RIG_INV.T) @ RIG.T
    d = np.stack((ds[:,:91],ds[:,91:]),axis=-1)
    k = 4*WAVELENGTH/NA**2
    mid = -k*(c[:,:,3]-c[:,:,3].mean(axis=1,keepdims=True))
    ast = k*c[:,:,4]
    wave = np.einsum("fij,nfj->nfi", G, c[:,:,4:], optimize=True)
    return np.concatenate((-d*(WAVELENGTH/NA/specs[0]),
                           ((2*mid+ast)/specs[1])[:,:,None],
                           ((2*mid-ast)/specs[1])[:,:,None],
                           (ast/specs[3])[:,:,None], wave*(WAVELENGTH/specs[2])),axis=2)


def ratios(values):
    d = np.linalg.norm(values[:,:,:2],axis=2).max(axis=1)
    h = values[:,:,2:4]
    ipd = .5*(h.max(axis=(1,2))-h.min(axis=(1,2)))
    w = np.linalg.norm(values[:,:,5:],axis=2).max(axis=1)
    ast = np.abs(values[:,:,4]).max(axis=1)
    return np.stack((d,ipd,w,ast),axis=1)


def wilson(success, total, z=1.959963984540054):
    if not total:
        return [0.,1.]
    p = success/total
    den = 1+z*z/total
    midpoint = (p+z*z/(2*total))/den
    radius = z*np.sqrt(p*(1-p)/total+z*z/(4*total**2))/den
    return [max(0., midpoint-radius),min(1.,midpoint+radius)]


class OnlineCase:
    def __init__(self, archive, S, G, specs):
        self.specs = np.asarray(specs, dtype=float)
        self.s = S
        self.G = G
        self.minimax_model = None
        self.ids = archive["ids"].astype(int)
        self.z = tuple(int(i) for i in archive["z"].ravel())
        self.xy = tuple(int(i) for i in archive["xy"].ravel())
        cols = archive["cols"].ravel().astype(int)
        self.u0 = np.zeros((len(self.ids),136))
        self.u0[:,cols] = archive["u"]
        assert len(self.ids)==len(set(self.ids)) and set(self.z).isdisjoint(self.xy)
        assert np.all(np.isfinite(archive["post"])) and tuple(archive["post"].shape[1:])==(91,37)
        by_candidate = [2, *(5*z+2 for z in self.z), 135, 132]
        self.col_map = {c:i for i,c in enumerate(by_candidate)}
        s = S[:,:,by_candidate].transpose(2,0,1)
        self.A = features(s, G, specs).reshape(len(by_candidate),-1)
        self.sf = s[:,:,3] @ PROJ[0]
        focused_S = self.s-self.s[:,:,132,None]*(PROJ[0]@self.s[:,3,:])/(PROJ[0]@self.s[:,3,132])
        calibration=np.array([PROJ[t]@focused_S[:,j,:] for j,t in
                              [(1,1),(3,3),(1,6),(4,3),(6,1),(8,0)]])
        self.calibration=calibration/np.maximum(np.linalg.norm(calibration,axis=1,keepdims=True),1e-16)
        self.wi = self.col_map[132]
        assert abs(self.sf[self.wi])>.01
        self.offline_metrics = archive["metrics"]
        if self.offline_metrics.shape!=(len(self.ids),4) or not np.isfinite(self.offline_metrics).all():
            raise ValueError("Offline archive must contain finite physical gates in NCE/IPD/RMS/AST order")
        check_ids=np.unique(np.linspace(0,len(self.ids)-1,min(4,len(self.ids))).astype(int))
        checked=ratios(features(archive["post"][check_ids],G,specs))*specs
        checked*=((WAVELENGTH+.001*self.u0[check_ids,135])/WAVELENGTH)[:,None]
        np.testing.assert_allclose(checked,self.offline_metrics[check_ids],atol=1.e-7,rtol=1.e-8)
        self.offpass = (self.offline_metrics <= self.specs).all(axis=1)
        archived = "drift_wave" in archive
        drift_wave = np.asarray(archive["drift_wave"], dtype=float) if archived else drift(self.ids)
        if drift_wave.shape != archive["post"].shape or not np.isfinite(drift_wave).all():
            raise ValueError("Expected one finite 91-by-37 exposure drift in waves per sample")
        c = archive["post"] + drift_wave
        self.c0 = c
        self.cfocus = c[:,:,3] @ PROJ[0]
        values = features(c, G, specs)
        self.init = values.reshape(len(c),-1)
        self.pre = ratios(values)*((WAVELENGTH+.001*self.u0[:,135])/WAVELENGTH)[:,None]

    def prepare_minimax(self, active_z):
        if self.minimax_model is None:
            # The delivery solver used offline supports prior absolute positions.
            self.minimax_model=OnlineGateModel(self.s,self.G,self.specs)
        return Bounded(self.minimax_model,active_z,[])

    def axial_rank(self, active_z):
        idx = [2,*(5*z+2 for z in active_z),135]
        sv=np.linalg.svd(self.calibration[:,idx]*ACTUATOR_LIMITS[:-1],compute_uv=False)
        rk=int((sv>sv[0]*1e-8).sum())
        return rk,float(sv[0]/sv[-1]) if sv[-1]>0 else float("inf")

    def solve(self, z4):
        idx = [2, *(5*z+2 for z in z4), 135, 132]
        assert len(z4)==4 and set(z4).issubset(self.z)
        loc = np.array([self.col_map[c] for c in idx])
        start = self.u0[:,idx]
        lo = (-ACTUATOR_LIMITS - start)/ACTUATOR_LIMITS
        hi = ( ACTUATOR_LIMITS - start)/ACTUATOR_LIMITS
        assert (lo<=1e-8).all() and (hi>=-1e-8).all()
        lo=np.minimum(lo,0)
        hi=np.maximum(hi,0)
        response = self.A[loc]*ACTUATOR_LIMITS[:,None]
        focus = self.sf[loc]*ACTUATOR_LIMITS
        ws_anchor = -self.cfocus/focus[-1]
        ws_ratio = -focus[:-1]/focus[-1]
        in_focus = response[:-1]+ws_ratio[:,None]*response[-1]
        ordinate = self.init+ws_anchor[:,None]*response[-1]
        # Penalize the squared fraction of incremental online travel. For a
        # failing sample the second-stage max-utilization solve removes this penalty.
        q,r = np.linalg.qr(np.vstack((in_focus.T,np.eye(6))),mode="reduced")
        target = -(ordinate @ q[:-6])
        act = solve_triangular(r,target.T,check_finite=False).T.copy()
        clipped = (act<lo[:,:-1]-1e-10).any(axis=1)|(act>hi[:,:-1]+1e-10).any(axis=1)
        for i in np.flatnonzero(clipped):
            sol = lsq_linear(r,target[i],bounds=(lo[i,:-1],hi[i,:-1]),method="bvls",tol=1.e-11)
            if not sol.success:
                raise RuntimeError(f"bounded online solve failed for sample {self.ids[i]}")
            act[i]=sol.x
        act=np.clip(act,lo[:,:-1],hi[:,:-1])
        req = ws_anchor + act@ws_ratio
        ws = np.clip(req,lo[:,-1],hi[:,-1])
        limited = abs(ws-req)>1e-9
        # A saturated wafer stage is a genuine loss of common-focus reach. Evaluate
        # its physical state and record a separate physical tracking failure.
        u = np.column_stack((act,ws))
        end = start+u*ACTUATOR_LIMITS
        assert (np.abs(end) <= ACTUATOR_LIMITS+1e-7).all()
        change = (self.init+u@response).reshape(-1,91,38)
        value = ratios(change)*((WAVELENGTH+.001*end[:,5])/WAVELENGTH)[:,None]
        delta = u*ACTUATOR_LIMITS
        err = (ws-req)*focus[-1]
        failures = np.flatnonzero(self.offpass & ((value.max(axis=1)>1)|limited))
        if failures.size:
            solver = self.prepare_minimax(z4)
            # The shared physical solver orders WS before lambda.
            order = [0,1,2,3,4,6,5]
            for i in failures:
                station = start[i,order]
                trial,_,_ = solver.solve(self.c0[i],prior=station,warm=end[i,order],iters=65)
                final = trial[order]
                if not np.isfinite(final).all() or np.any(abs(final)>ACTUATOR_LIMITS+1e-7):
                    continue
                inc = final-start[i]
                ferr = self.cfocus[i]+focus@(inc/ACTUATOR_LIMITS)
                if abs(ferr)>1e-7:
                    continue
                fit = (self.init[i]+(inc/ACTUATOR_LIMITS)@response).reshape(1,91,38)
                metrics = ratios(fit)[0]*(1+.001*final[5]/WAVELENGTH)
                if metrics.max()<value[i].max() or limited[i]:
                    value[i],end[i],delta[i],err[i],limited[i] = metrics,final,inc,ferr,False
        return value,end,delta,limited,err

    def record(self, z4, save=None):
        vv,end,inc,limited,focus_error = self.solve(z4)
        per = vv<=1
        acceptable = per.all(axis=1) & ~limited
        both = self.offpass & acceptable
        use = abs(end)/ACTUATOR_LIMITS
        n=len(per)
        no=int(self.offpass.sum())
        nb=int(both.sum())
        joint_ci=wilson(nb,n)
        conditional_ci=wilson(nb,no)
        vec = vv.max(axis=1)
        maximum = use.max(axis=1)
        rk,condition=self.axial_rank(z4)
        out = dict(z4=list(z4),n=n,axial_rank=rk,axial_condition=condition,offline_pass=no,after_drift_without_control_pass=int(
                   ((self.pre<=1).all(axis=1)&self.offpass).sum()),
                   online_pass_after_offline=nb,
                   offline_and_online_pass=nb,chain_yield=nb/n,
                   online_conditional=nb/no if no else 0.,
                   chain_CI95=joint_ci,conditional_CI95=conditional_ci,
                   chain_L95=wilson(nb,n,1.6448536269514722)[0],
                   conditional_L95=wilson(nb,no,1.6448536269514722)[0],
                   ratio_p95=float(np.percentile(vec,95)),stroke_ratio_p95=float(np.percentile(maximum,95)),
                   any_saturated=int(np.sum(maximum>=1-1e-8)),ws_focus_unreachable=int(limited.sum()),
                   active_Z_stroke_ratio_p95=float(np.percentile(np.max(use[:,1:5],axis=1),95)),
                   RMS_z5_z37_zemax_linear=True)
        for j,name in enumerate(METRICS):
            out[name+"_p95_nm"] = float(np.percentile(vv[:,j]*self.specs[j],95))
            out[name+"_fails"] = int((~per[:,j]).sum())
        if save is not None:
            np.savez_compressed(save, ids=self.ids, z4=z4,z=self.z,xy=self.xy,cols=[2,*(5*z+2 for z in z4),135,132],
                              offline_start=end-inc,delta=inc,final=end,specs=self.specs,
                              offline_metrics_nm=self.offline_metrics,initial_online_metrics_nm=self.pre*self.specs,
                              post_online_metrics_nm=vv*self.specs,offline_pass=self.offpass,
                              chain_pass=both,wafer_focus_reached=~limited,wafer_focus_error_waves=focus_error)
        return out


class OnlineGateModel(Base):
    def __init__(self, S, G, specs):
        self.s,self.G=S,G
        self.sc=np.array([WAVELENGTH/NA,4*WAVELENGTH/NA**2,WAVELENGTH,4*WAVELENGTH/NA**2])/specs
        self.fullD=self.sc[0]*align_d(S[:,1:3])
        self.fullH=self.sc[1]*np.vstack((-S[:,3]+S[:,4]/2,-S[:,3]-S[:,4]/2))
        self.fullW=self.sc[2]*(G@S[:,4:])
        self.fullA=self.sc[3]*S[:,4]

    def cfg_for(self,z,xy):
        if len(z)!=4 or len(xy)!=0:
            raise ValueError("Online minimax uses four Z frames and no XY frames")
        cols,_,disk,names=super().cfg_for(z,xy)
        # GateModel's public interface lists WS-Z first and wavelength last.
        return cols,ACTUATOR_LIMITS[[0,1,2,3,4,6,5]],disk,names
