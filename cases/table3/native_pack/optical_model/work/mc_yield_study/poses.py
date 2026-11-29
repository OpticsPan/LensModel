"""Native, simultaneous Table 3 error and actuator poses for the conditional MC pilot."""
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"zernike_sensitivity"))
from mechanics import FRONTS, Mechanics
from dispersion import EndpointMaterials
from verify_mechanics import pose

FIGURE_SURFACES=(8,28,44)  # Rear L4, rear L14, front L22 in the original prescription.
FIGURE_TERMS=(5,6,7,8)     # Standard sag modes (two astigmatism and two coma modes).
Z_LENSES=(3,6,8,9,10,19)
XY_LENSES=(4,11,13,15)
COMMANDS=("RS-Z",)+tuple(f"L{i}-Z" for i in Z_LENSES)+tuple(
    f"L{i}-{axis}" for i in XY_LENSES for axis in ("X","Y"))+("WS-Z","lambda")

def truncated_normal(rng,shape):
    v=rng.normal(size=shape)
    while np.any(bad:=np.abs(v)>3):
        v[bad]=rng.normal(size=int(bad.sum()))
    return v

def draw(seed):
    """Return independent error arrays. Figure error is nm SAG (not transmitted WFE).

    Lens XYZ/RxRy in µm/µrad: symmetrically truncated N(0,5²) at ±15.
    Each of four surface terms: symmetrically truncated N(0,1 nm²) at ±3 nm.
    The three circular prescription semi-diameters serve as sag normalization radii.
    """
    rng=np.random.default_rng(seed)
    m=np.zeros((27,5))
    m[1:26]=5*truncated_normal(rng,(25,5))
    return m,truncated_normal(rng,(3,4))

def with_commands(mechanical,u):
    """Add commands to pre-existing lens poses, retaining (not replacing) errors."""
    u=np.asarray(u,dtype=float)
    if u.shape!=(17,) or not np.isfinite(u).all():
        raise ValueError("17 finite commands required in COMMANDS order")
    m=np.array(mechanical,dtype=float,copy=True)
    m[0,2]+=u[0]
    m[list(Z_LENSES),2]+=u[1:7]
    m[list(XY_LENSES),:2]+=u[7:15].reshape(4,2)
    m[26,2]+=u[15]
    return m,float(u[16])

def rigid(row):
    """Local front-vertex decenter followed by right-handed intrinsic Rx, Ry."""
    x,y,z,rx,ry=row
    sx,cx=math.sin(rx*1e-6),math.cos(rx*1e-6)
    sy,cy=math.sin(ry*1e-6),math.cos(ry*1e-6)
    return np.array([[cy,0,sy,x*.001],[sx*sy,cx,-sx*cy,y*.001],
                     [-cx*sy,sx,cx*cy,z*.001],[0,0,0,1.]])

def euler_xyz(R):
    """Zemax Decenter_Tilt order: rotation matrix = Rx · Ry · Rz."""
    return np.rad2deg([math.atan2(-R[1,2],R[2,2]),math.asin(np.clip(R[0,2],-1,1)),
                       math.atan2(-R[0,1],R[0,0])])

class PhysicalState:
    """Initialize from the original 53-surface system after configuring the field grid."""
    def __init__(self,system,zos):
        self.system,self.zos=system,zos
        self.mechanics=Mechanics(system,zos)
        self.reference_cb=self.mechanics.reference_cb
        self.materials=EndpointMaterials(system,zos,self.mechanics)
        self.last_pm=0.
        self.last_figure=np.zeros((3,4))
        self.last_m=np.zeros((27,5))
        lde=system.LDE
        self.s=[lde.GetSurfaceAt(i) for i in range(53)]
        self.before=[s.TiltDecenterData for s in self.s]
        self.base=np.array([np.linalg.inv(pose(lde,0))@pose(lde,i) for i in range(53)])
        self.figcells=[]
        sc=zos.Editors.LDE.SurfaceColumn
        self.wafer_pose_cells=[self.mechanics.ws_cb.GetSurfaceCell(getattr(sc,f"Par{i}"))
                               for i in (1,2,3,4,5)]
        for i in FIGURE_SURFACES:
            s=self.s[i]
            previous=(s.Radius,s.Thickness,s.SemiDiameter,s.Material,s.Conic)
            assert s.ChangeType(s.GetSurfaceTypeSettings(zos.Editors.LDE.SurfaceType.ZernikeStandardSag))
            assert previous==(s.Radius,s.Thickness,s.SemiDiameter,s.Material,s.Conic)
            s.GetSurfaceCell(sc.Par13).IntegerValue=max(FIGURE_TERMS)
            s.GetSurfaceCell(sc.Par14).DoubleValue=s.SemiDiameter
            self.figcells.append([s.GetSurfaceCell(getattr(sc,f"Par{14+term}")) for term in FIGURE_TERMS])
        self.last_local=np.column_stack(
            (np.array([s.Thickness for s in self.s[:52]]),np.zeros((52,5))))
        self.last_targets=self.base.copy()

    def targets(self,mechanical):
        """Required front/rear poses in the physical reticle frame, including fixed stop."""
        T=self.base.copy()
        for group,first in enumerate(FRONTS,1):
            aff=self.base[first]@rigid(mechanical[group])@np.linalg.inv(self.base[first])
            T[first:first+2]=aff@self.base[first:first+2]
        T[52]=self.base[52]@rigid(mechanical[26])
        T[1:]=np.linalg.inv(rigid(mechanical[0]))@T[1:]
        return T

    def apply(self,mechanical,figure,delta_pm=0.):
        """Set the full physical state from nominal; inputs are absolute, repeatedly reusable."""
        mechanical,figure=np.asarray(mechanical,float),np.asarray(figure,float)
        if mechanical.shape!=(27,5) or figure.shape!=(3,4) or not all(
            np.all(np.isfinite(x)) for x in (mechanical,figure,delta_pm)):
            raise ValueError("Expected finite (27,5) physical poses and (3,4) sag modes")
        if not np.array_equal(mechanical,self.last_m):
            T=self.targets(mechanical)
            rel=np.linalg.inv(T[:-1])@T[1:]
            local=np.array([[r[2,3],r[0,3],r[1,3],*euler_xyz(r[:3,:3])] for r in rel])
            properties=("BeforeSurfaceDecenterX","BeforeSurfaceDecenterY","BeforeSurfaceTiltX",
                        "BeforeSurfaceTiltY","BeforeSurfaceTiltZ")
            for r,k in np.argwhere(np.abs(local-self.last_local)>1e-12):
                val=float(local[r,k])
                if k==0:
                    self.s[r].Thickness=val
                elif r==51:
                    self.wafer_pose_cells[k-1].DoubleValue=val
                else:
                    setattr(self.before[r+1],properties[k-1],val)
            self.last_local=local
            self.last_targets=T
            self.last_m=mechanical.copy()
        for r,k in np.argwhere(figure!=self.last_figure):
            self.figcells[r][k].DoubleValue=float(figure[r,k])*1e-6 # nm sag to mm sag
        self.last_figure=figure.copy()
        if delta_pm!=self.last_pm:
            self.mechanics.wave.Wavelength=self.mechanics.wave0+float(delta_pm)*1e-6
            if delta_pm:
                self.materials.apply(delta_pm)
            else:
                self.materials.restore()
            self.last_pm=float(delta_pm)

    def verify_poses(self):
        obj=np.linalg.inv(pose(self.system.LDE,0))
        actual=np.array([obj@pose(self.system.LDE,i) for i in range(53)])
        err=np.abs(actual-self.last_targets)
        return float(np.max(err[:,:3,3])),float(np.max(err[:,:3,:3]))
