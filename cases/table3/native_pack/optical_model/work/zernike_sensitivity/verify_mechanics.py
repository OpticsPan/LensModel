"""Check native 3-D poses against an independent rigid-transform model and optical RS traces."""
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from mechanics import Mechanics, GROUPS, FRONTS, AXES

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).parent
sys.path.insert(0, str(ROOT / "outputs/wavefront_reanalysis_13x7"))
from zemax_sweep import launch


def pose(lde, number):
    native = lde.GetGlobalMatrix(number,*([0.]*12))
    assert native[0]
    value=np.eye(4)
    value[:3,:3]=np.array(native[1:10]).reshape(3,3)
    value[:3,3]=native[10:]
    return value


def move(axis, amount):
    t=np.eye(4)
    if axis in ("X","Y","Z"):
        t[("X","Y","Z").index(axis),3]=amount*1e-3
    else:
        q=amount*1e-6
        c,s=math.cos(q),math.sin(q)
        if axis=="Rx":
            t[1:3,1:3]=[[c,-s],[s,c]]
        else:
            t[0,0],t[2,0],t[0,2],t[2,2]=c,-s,s,c
    return t


def optical_rows(system,Z):
    mfe=system.MFE
    if mfe.NumberOfOperands>1:
        mfe.RemoveOperandsAt(2,mfe.NumberOfOperands-1)
    rows=[]
    for term in (2,3,4,5,25,37):
        op=mfe.GetOperandAt(1) if not rows else mfe.AddOperand()
        op.ChangeType(Z.Editors.MFE.MeritOperandType.ZERN)
        for key,val in ((1,term),(2,1),(3,2),(4,49),(5,0),(7,1)):
            op.GetOperandCell(getattr(Z.Editors.MFE.MeritColumn,"Param"+str(key))).IntegerValue=val
        op.Weight=1.
        rows.append(op)
    return rows


def main():
    os.environ["TEMP"]=os.environ["TMP"]=str(WORK)
    source=ROOT/"outputs/wavefront_reanalysis_13x7/US6788387_Table3_91_fields.zos"
    copy=Path(tempfile.mkdtemp(prefix="mechanical_qa_",dir=WORK))/"model.zos"
    shutil.copyfile(source,copy)
    Z,conn,app=launch()
    try:
        system=app.PrimarySystem
        assert system.LoadFile(str(copy),False)
        mm=Mechanics(system,Z)
        lde=mm.lde
        # Use the original reticle coordinate frame for invariant comparisons even if
        # Zemax changes the absolute global gauge at S1 during a perturbation.
        rel0=np.linalg.inv(pose(lde,0))
        base={s:rel0@pose(lde,s) for s in range(55)}
        maxpos=maxori=0.
        n=0
        for group in GROUPS[:-1]:
            mm.select(group)
            pivot=0 if group=="RS" else (52 if group=="WS" else FRONTS[int(group[1:])-1])
            tested = sorted(set(([1,35,54] if group=="RS" else
                          ([51,52,53,54] if group=="WS" else [pivot-1,pivot,pivot+1,pivot+2,35,54]))))
            for axis in AXES:
                for val in (-1.,1.):
                    mm.set_state(axis,val)
                    transform=move(axis,val)
                    ref=np.linalg.inv(pose(lde,0))
                    for sid in tested:
                        actual=ref@pose(lde,sid)
                        if group=="RS":
                            expected=np.linalg.inv(transform)@base[sid]
                        elif (group=="WS" and sid>=52) or (group!="WS" and sid in (pivot,pivot+1)):
                            expected=base[pivot]@transform@np.linalg.inv(base[pivot])@base[sid]
                        else:
                            expected=base[sid]
                        pos=np.max(np.abs(actual[:3,3]-expected[:3,3]))
                        ori=np.max(np.abs(actual[:3,:3]-expected[:3,:3]))
                        if pos>2e-9 or ori>1e-12:
                            raise AssertionError((group,axis,val,sid,pos,ori,actual.tolist(),expected.tolist()))
                        maxpos,maxori=max(maxpos,pos),max(maxori,ori)
                        n+=1
            mm.reset()
        mm.select("lambda")
        for val in (-1,1):
            mm.set_state("lambda",val)
            assert abs(mm.wave.Wavelength-(mm.wave0+val*1e-6))<1e-14
        mm.reset()
        mm.set_reference(6.5,0.)
        rows=optical_rows(system,Z)
        def read():
            system.MFE.CalculateMeritFunction()
            out=np.array([r.Value for r in rows])
            assert np.isfinite(out).all()
            return out
        ff=system.SystemData.Fields.GetField(49)
        obj=mm.surfaces[0]
        thickness=obj.Thickness
        x,y=ff.X,ff.Y
        assert abs(x+26)<1e-9 and abs(y)<1e-9
        nominal=read()
        optical={}
        for axis in AXES:
            mm.select("RS"); mm.set_state(axis,1.)
            native=read(); mm.reset()
            new=move(axis,1.)@np.array([x,y,0.,1.])
            ff.X,ff.Y=new[:2].tolist()
            obj.Thickness=thickness-new[2]
            independent=read()
            ff.X,ff.Y=x,y; obj.Thickness=thickness
            optical[axis]={"max_abs_delta_waves":float(max(abs(native-independent))),
                           "z2_response_waves":float(native[0]-nominal[0]),
                           "z3_response_waves":float(native[1]-nominal[1]),
                           "z4_response_waves":float(native[2]-nominal[2])}
            assert optical[axis]["max_abs_delta_waves"] < 2e-7, (axis,optical[axis])
        report=dict(native_pose_checks=n,max_position_error_mm=maxpos,max_rotation_entry_error=maxori,
                    center_wavelength_um=mm.wave0,physical_surfaces=FRONTS,
                    reticle_optical_comparison=optical)
        (WORK/"mechanics_check.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report),flush=True)
    finally:
        app.CloseApplication()


if __name__=="__main__":
    main()
