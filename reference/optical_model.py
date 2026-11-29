"""Portable linearized four-gate model. Optical data must come from the given prescription."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy.optimize import minimize


GATES = ("NCE", "IPD", "RMS", "AST")


def pupil_factor(basis, weights):
    """Return G with ||G @ a|| = weighted RMS of a mean-subtracted Fringe Z5–Z37 OPD."""
    basis = np.asarray(basis, float)
    w = np.asarray(weights, float)
    if basis.ndim != 2 or basis.shape != (w.size, 33) or w.ndim != 1:
        raise ValueError("Expected an n_pixel × 33 real Fringe basis and n_pixel weights")
    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Invalid effective pupil weights")
    basis, w = basis[w > 0], w[w > 0]
    if not np.isfinite(basis).all():
        raise ValueError("Invalid basis on the effective pupil")
    w = w / w.sum()
    centered = (basis - w @ basis) * np.sqrt(w[:, None])
    _, r = np.linalg.qr(centered, mode="reduced")
    if r.shape != (33, 33):
        raise ValueError("At least 33 weighted pupil pixels are required")
    return r


@dataclass(frozen=True)
class Mount:
    z: tuple
    xy: tuple


class Model:
    """Column labels, field samples, mechanical design, and full-field pupil metrics."""

    @classmethod
    def load(cls, config, arrays):
        with np.load(arrays, allow_pickle=False) as data:
            return cls(json.loads(Path(config).read_text(encoding="utf-8-sig")), **dict(data))

    def __init__(self, cfg, S, fingerprint, field_xy_mm, dof_names, pupil_G):
        self.cfg = cfg
        if cfg.get("evaluation_scope", "offline") != "offline":
            raise ValueError("This controller evaluates manufacturing and assembly compensation offline")
        self.xy_constraint = cfg.get("xy_constraint", "independent")
        if self.xy_constraint not in ("independent", "elliptical"):
            raise ValueError("Choose independent or elliptical X/Y travel")
        self.s, self.fp, self.xy, self.g = map(
            lambda a: np.asarray(a, float), (S, fingerprint, field_xy_mm, pupil_G))
        self.labels = list(map(str, dof_names))
        nf, nz, nd = self.s.shape
        if (nz != 37 or self.fp.shape != (nf, 37) or self.xy.shape != (nf, 2)
                or self.g.shape != (nf, 33, 33) or len(self.labels) != nd or len(set(self.labels)) != nd
                or nf < 1 or not all(np.isfinite(a).all() for a in (self.s, self.fp, self.xy, self.g))):
            raise ValueError("Invalid S, fingerprint, pupil factors, field coordinates, or DOF labels")
        self.col = {name: i for i, name in enumerate(self.labels)}
        self.lenses = cfg["lenses"]
        self.mandatory = tuple(cfg[k] for k in ("reticle_z", "wavelength", "wafer_z"))
        physical = [*self.mandatory, *(l[a] for l in self.lenses.values() for a in ("z", "x", "y"))]
        if not set(physical) <= set(self.labels) or len(set(physical)) != len(physical):
            raise ValueError("Lens and mandatory actuator labels must be present and distinct")
        self.travel = np.zeros(nd)
        for label in physical:
            self.travel[self.col[label]] = float(cfg["absolute_limits"][label])
        if not np.isfinite(self.travel).all() or any(self.travel[self.col[n]] <= 0 for n in physical):
            raise ValueError("Each controllable DOF requires a positive finite absolute stroke")
        self.limits = np.array([cfg["limits_nm"][g] for g in GATES], float)
        self.lambda0 = float(cfg["wavelength_nm"])
        self.na = float(cfg["image_NA"])
        if not all(np.isfinite(v) and v > 0 for v in [*self.limits,self.lambda0,self.na]):
            raise ValueError("Expected positive finite wavelength, NA and physical gates")
        self.scale = np.array(cfg["signed_nm_per_wave"], float)
        if self.scale.shape != (3,) or not np.isfinite(self.scale).all() or np.any(self.scale == 0):
            raise ValueError("Provide signed translations for tilt, common defocus and H-minus-V astigmatism")
        if self.lambda0 <= self.travel[self.col[self.mandatory[1]]] * .001:
            raise ValueError("The permitted wavelength commands include nonpositive wavelengths")
        degree = int(cfg["polynomial_degree"])
        if degree < 0:
            raise ValueError("Invalid field polynomial degree")
        field_scale = np.asarray(cfg["field_scale_mm"], float)
        if field_scale.shape != (2,) or not np.all(np.isfinite(field_scale) & (field_scale > 0)):
            raise ValueError("Provide positive X/Y fit scales")
        origin = np.asarray(cfg["field_origin_mm"], float)
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError("Provide a finite two-dimensional field origin")
        x, y = ((self.xy - origin) / field_scale).T
        powers = [(d-j, j) for d in range(degree+1) for j in range(d+1)]
        basis = np.column_stack([x**i * y**j for i,j in powers])
        if np.linalg.matrix_rank(basis) < len(powers):
            raise ValueError("Insufficient field sampling for this polynomial basis")
        self.projection = np.linalg.pinv(basis)
        self.focus_row = self.projection[0]
        self.focus = self.focus_row @ self.s[:, 3]
        self.iws = self.col[self.mandatory[2]]
        if abs(self.focus[self.iws]) < 1e-12:
            raise ValueError("Wafer Z has no measured common-focus lever")
        self.lam = self.col[self.mandatory[1]]
        # WS follows the same fitted intercept during controllability screening.
        followed = self.s - self.s[:, :, self.iws, None] * (self.focus / self.focus[self.iws])
        self.lm = {}
        for channel in ("z", "x", "y"):
            rows = []
            for j, a, b in cfg["calibration_modes"][channel]:
                if not 1 <= j <= 37 or (a,b) not in powers:
                    raise ValueError(f"Invalid field mode {(j,a,b)}")
                rows.append(self.projection[powers.index((a,b))] @ followed[:, j-1])
            if not rows:
                raise ValueError("Specify the calibration modes for each of z, x and y")
            self.lm[channel] = np.array(rows)
        self.rigid = np.c_[np.r_[np.ones(nf),np.zeros(nf)], np.r_[np.zeros(nf),np.ones(nf)],
                           np.r_[-self.xy[:,1], self.xy[:,0]]]
        self.rigid_inv = np.linalg.pinv(self.rigid)
        self.conflicts = [frozenset((tuple(a), tuple(b))) for a,b in cfg.get("forbidden_pairs",[])]
        if any(k not in self.lenses or t not in ("z","xy") for pair in self.conflicts for k,t in pair):
            raise ValueError("Unknown lens or role in forbidden_pairs")
        for channel in ("z","xy"):
            pool = cfg["candidate_"+channel]
            if len(set(pool)) != len(pool) or not set(pool) <= self.lenses.keys():
                raise ValueError("Invalid candidate pool for "+channel)
        self.relative_rank_tol = cfg.get("rank_rtol", 1e-8)
        if not 0 < self.relative_rank_tol < 1:
            raise ValueError("rank_rtol must lie strictly between zero and one")

    def feasible(self, z, xy):
        roles = {(i,"z") for i in z} | {(i,"xy") for i in xy}
        return (len(z)==len(set(z)) and len(xy)==len(set(xy)) and set(z).isdisjoint(xy)
                and set(z)<=set(self.cfg["candidate_z"]) and set(xy)<=set(self.cfg["candidate_xy"])
                and not any(pair <= roles for pair in self.conflicts))

    def indices(self, z, xy):
        names = [self.mandatory[0], *(self.lenses[i]["z"] for i in z)]
        disks = []
        for i in xy:
            if self.xy_constraint == "elliptical":
                disks.append((len(names),len(names)+1))
            names.extend([self.lenses[i]["x"], self.lenses[i]["y"]])
        names.extend([self.mandatory[1], self.mandatory[2]])
        return np.array([self.col[n] for n in names], int), disks

    def controllability(self, channel, lenses):
        names = [self.lenses[i][channel] for i in lenses]
        if channel=="z":
            names.extend(self.mandatory[:2])
        idx = [self.col[n] for n in names]
        A = self.lm[channel] * self.travel
        row_scale = np.linalg.norm(A,axis=1)
        A = A[:,idx] / np.maximum(row_scale[:,None],1e-30)
        s = np.linalg.svd(A, compute_uv=False)
        rank = np.count_nonzero(s > (s[0]*self.relative_rank_tol if s.size else 0))
        # Smallest singular value when full row rank; ridge log-volume also orders partial sets.
        return int(rank), float(s[-1] if rank == len(row_scale) else 0), float(np.log1p(1e4*s*s).sum())

    def geometry(self, wave):
        """Linear projections at lambda0. wave shape (F,37,K) -> D,H/RMS/AST per column."""
        tilt, focus, ast = self.scale
        d = tilt * wave[:,1:3]
        if self.cfg["wafer_rigid_registration"]:
            stacked = np.concatenate((d[:,0],d[:,1]),axis=0)
            d = np.stack(np.split(stacked-self.rigid@(self.rigid_inv@stacked),2),axis=1)
        mid, delta = focus*wave[:,3], ast*wave[:,4]
        return (d,np.concatenate((mid+delta/2,mid-delta/2)),self.lambda0*(self.g@wave[:,4:]),delta)

    def metrics(self, wave, lambda_pm=0.):
        d, h, w, a = self.geometry(wave[:,:,None])
        return np.array([np.linalg.norm(d[:,:,0],axis=1).max(),np.ptp(h),
                         np.linalg.norm(w[:,:,0],axis=1).max(),abs(a).max()])*(1+.001*lambda_pm/self.lambda0)

    def lower_bounds(self):
        return (max(len(self.lm["z"])-2,0),
                max(len(self.lm["x"]),len(self.lm["y"])))

    def validate_mount(self, mount):
        if not self.feasible(mount.z,mount.xy):
            raise ValueError("Invalid mount configuration")
        for channel, ids in (("z",mount.z),("x",mount.xy),("y",mount.xy)):
            if self.controllability(channel,ids)[0] != len(self.lm[channel]):
                raise ValueError(f"Rank-deficient {channel} calibration on {ids}")


class Controller:
    """Bounded four-gate epigraph at the nominal wavelength and nearest reachable Z4 intercept."""

    def __init__(self, model, z, xy):
        self.m = model
        self.cols,self.disks = model.indices(z,xy)
        self.strokes = model.travel[self.cols]
        self.responses = model.s[:,:,self.cols]*self.strokes
        self.f = model.focus[self.cols]*self.strokes
        self.d,self.h,self.w,self.a = [v/lim for v,lim in zip(model.geometry(self.responses),model.limits)]

    def solve(self, wave, prior):
        """Inputs are the current wave and absolute start positions, including locked axes."""
        m = self.m
        start = prior[self.cols]/self.strokes
        c = [v[...,0]/lim for v,lim in zip(m.geometry(wave[:,:,None]),m.limits)]
        intercept = m.focus_row@wave[:,3]
        target = self.f@start - intercept
        pos = np.sign(self.f)
        for p in self.disks:
            p=list(p)
            length=np.linalg.norm(self.f[p])
            pos[p]=self.f[p]/length if length else 0.
        support=self.f@pos
        achievable=np.clip(target,-support,support)
        extreme=pos if achievable>=self.f@start else -pos
        shift=extreme-start
        fshift=self.f@shift
        anchor=start + shift*((achievable-self.f@start)/fshift if abs(fshift)>1e-16 else 0.)
        n=len(start)

        def optics(v):
            delta=v-start
            return c[0]+self.d@delta,c[1]+self.h@delta,c[2]+self.w@delta,c[3]+self.a@delta

        def norms(d,h,w,a):
            return max(np.linalg.norm(d,axis=1).max(),np.ptp(h),np.linalg.norm(w,axis=1).max(),abs(a).max())

        d,h,w,a=optics(anchor)
        x0=np.r_[anchor,norms(d,h,w,a),.5*(h.max()+h.min())]
        def inequalities(x):
            v,t,center=x[:n],x[n],x[-1]
            d,h,w,a=optics(v)
            circle=[1-v[i]**2-v[j]**2 for i,j in self.disks]
            return np.r_[circle,t-np.linalg.norm(d,axis=1),t*.5-h+center,t*.5+h-center,
                         t-np.linalg.norm(w,axis=1),t-a,t+a]

        def jacobian(x):
            v=x[:n]
            d,h,w,a=optics(v)
            def norm_jac(val,slope):
                norm=np.maximum(np.linalg.norm(val,axis=1),1e-25)
                return -np.einsum("fi,fik->fk",val,slope)/norm[:,None]
            circle=np.zeros((len(self.disks),n))
            for k,pair in enumerate(self.disks):
                circle[k,list(pair)]=-2*v[list(pair)]
            left=np.vstack((circle,norm_jac(d,self.d),-self.h,self.h,norm_jac(w,self.w),-self.a,self.a))
            nf=len(a); nh=len(h)
            return np.c_[left,np.r_[np.zeros(len(circle)),np.ones(nf),np.full(2*nh,.5),np.ones(3*nf)],
                         np.r_[np.zeros(len(circle)+nf),np.ones(nh),-np.ones(nh),np.zeros(3*nf)]]

        eq=np.r_[self.f,0,0]/support
        cons=[dict(type="ineq",fun=inequalities,jac=jacobian),
              dict(type="eq",fun=lambda x:eq@x-achievable/support,jac=lambda x:eq)]
        sol=minimize(lambda x:x[n],x0,jac=lambda x:np.r_[np.zeros(n),1.,0.],
                     bounds=[(-1.,1.)]*n+[(0,None),(None,None)],constraints=cons,method="SLSQP",
                     options={"maxiter":int(m.cfg.get("solver_iterations",100)),"ftol":1e-9})
        v=sol.x[:n]
        accepted=(np.isfinite(v).all() and np.max(abs(v))<=1+1e-8
                  and all(np.linalg.norm(v[list(p)])<=1+1e-8 for p in self.disks)
                  and abs(self.f@v-achievable)<1e-7 and norms(*optics(v))<=x0[n]+1e-7)
        if not accepted:
            v=anchor
        end=prior.copy()
        end[self.cols]=v*self.strokes
        final_wave=wave+self.responses@(v-start)
        focus_ok=abs(m.focus_row@final_wave[:,3])<=m.cfg.get("focus_tracking_tolerance_wave",1e-7)
        return final_wave,end,bool(focus_ok),bool(sol.success and accepted)
