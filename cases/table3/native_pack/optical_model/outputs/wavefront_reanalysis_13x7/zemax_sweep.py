"""Run the Table 3 91-field focus sweep using local OpticStudio's sequential ZOS-API.
Usage: python zemax_sweep.py [--pilot] [--output path] [--sampling 3]
Requires Windows, OpticStudio + API licence, pythonnet and the Table 3 glass catalogue.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import winreg
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "work" / "native_zernike_sweep"
DEFAULT_OUTPUT = ROOT / "outputs" / "wavefront_reanalysis_13x7"
MODEL = ROOT / "outputs" / "US6788387_Table3_M1652a.zos"
FIELDS = ROOT / "outputs" / "distortion_13x7" / "zemax_image_points.csv"
TERMS = list(range(1,38)) + [-1,-7,-8]
HEAD = ["field","z_nm"] + ["a%d" % a for a in range(1,38)] + ["fit_rms_waves","pv_chief_waves","pv_centroid_waves"]

def launch():
    import clr
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Zemax") as key:
        data_root=Path(winreg.QueryValueEx(key, "ZemaxRoot")[0])
    clr.AddReference(str(data_root / "ZOS-API" / "Libraries" / "ZOSAPI_NetHelper.dll"))
    import ZOSAPI_NetHelper
    if not ZOSAPI_NetHelper.ZOSAPI_Initializer.Initialize():
        raise RuntimeError("Could not initialize OpticStudio")
    install=Path(ZOSAPI_NetHelper.ZOSAPI_Initializer.GetZemaxDirectory())
    sys.path.append(str(install))
    clr.AddReference(str(install/"ZOSAPI_Interfaces.dll"))
    clr.AddReference(str(install/"ZOSAPI.dll"))
    import ZOSAPI as Z
    conn=Z.ZOSAPI_Connection()
    app=conn.CreateNewApplication()
    if app is None or not app.IsValidLicenseForAPI:
        raise RuntimeError("No OpticStudio API license")
    return Z,conn,app

def configure_fields(system, fields, Z):
    f=system.SystemData.Fields
    assert f.GetFieldType()==Z.SystemData.FieldType.ObjectHeight
    assert f.Normalization==Z.SystemData.FieldNormalizationType.Radial
    while f.NumberOfFields>1:
        assert f.RemoveField(f.NumberOfFields)
    for index,field in enumerate(fields):
        sf=f.GetField(1) if index==0 else f.AddField(0.0,0.0,1.0)
        if sf is None:
            raise RuntimeError("Field limit reached at %d"%(index+1))
        sf.X=float(field["object_x_mm"])
        sf.Y=float(field["object_y_mm"])
        sf.Weight=1.0
        sf.Comment=field["field"]
    f.ClearVignetting()
    assert f.NumberOfFields==len(fields)
    assert all(f.GetField(i+1).Weight==1.0 for i in range(len(fields)))

def quick_focus(system,Z,station):
    base=station.Thickness
    q=system.Tools.OpenQuickFocus()
    q.Criterion=Z.Tools.General.QuickFocusCriterion.RMSWavefront
    q.UseCentroid=True
    assert str(q.Criterion)=="RMSWavefront" and q.UseCentroid
    q.RunAndWaitForCompletion()
    q.Close()
    shifted=station.Thickness
    station.Thickness=base
    return (shifted-base)*1e6

def merit_block(system, Z, fields, samp):
    m=system.MFE
    if m.NumberOfOperands>1:
        m.RemoveOperandsAt(2,m.NumberOfOperands-1)
    n=0
    rows=[]
    for k,id in fields:
        group=[]
        for term in TERMS:
            op=m.GetOperandAt(1) if not n else m.AddOperand()
            op.ChangeType(Z.Editors.MFE.MeritOperandType.ZERN)
            for slot,name,value in [(1,'Term',term),(2,'Wave',1),(3,'Samp',samp),(4,'Field',k),(5,'Type',0),(7,'Vertex',0)]:
                cell=op.GetOperandCell(getattr(Z.Editors.MFE.MeritColumn,'Param'+str(slot)))
                # Defaults in unused slots correspond to a full pupil and epsilon = 0.
                cell.IntegerValue=value
            op.Weight=1.0
            group.append(op)
            n+=1
        rows.append((id,group))
    return rows

def sample(system,rows,station,base,z,writer):
    station.Thickness=base+z*1e-6
    system.MFE.CalculateMeritFunction()
    for name,group in rows:
        values=[row.Value for row in group]
        if any(not math.isfinite(v) for v in values) or values[-2]<=0:
            raise RuntimeError("Invalid ZERN data for %s z=%s: %s"%(name,z,values))
        writer.writerow([name,z]+values)
    print("native evaluation",z,"nm,",len(rows),"fields",flush=True)

def run(args):
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    SCRATCH.mkdir(parents=True,exist_ok=True)
    os.environ["TMP"]=os.environ["TEMP"]=str(SCRATCH)
    session=Path(tempfile.mkdtemp(prefix="sweep_",dir=SCRATCH))
    lens=session/MODEL.name
    shutil.copy(MODEL,lens)
    ref=list(csv.DictReader(FIELDS.open(encoding="utf-8-sig")))
    Z,conn,app=launch()
    t=time.perf_counter()
    try:
        sysopt=app.PrimarySystem
        assert sysopt.LoadFile(str(lens),False)
        assert sysopt.LDE.NumberOfSurfaces==53 and sysopt.LDE.StopSurface==35
        assert abs(sysopt.MFE.GetOperandValue(Z.Editors.MFE.MeritOperandType.INDX,1,1,0,0,0,0,0,0)-1.50839641)<1e-9
        assert abs(sysopt.SystemData.Wavelengths.GetWavelength(1).Wavelength-.248338)<1e-10
        assert str(sysopt.SystemData.RayAiming.RayAiming)=="Real"
        configure_fields(sysopt,ref,Z)
        if not args.pilot:
            variant=session/"US6788387_Table3_91_fields.zos"
            sysopt.SaveAs(str(variant))
            sysopt.New(False)
            assert sysopt.LoadFile(str(variant),False)
            field_table=sysopt.SystemData.Fields
            assert field_table.NumberOfFields==91 and all(
                abs(field_table.GetField(i+1).X-float(row["object_x_mm"]))<1e-12
                and abs(field_table.GetField(i+1).Y-float(row["object_y_mm"]))<1e-12
                and field_table.GetField(i+1).Weight==1 for i,row in enumerate(ref))
            shutil.copyfile(variant,out/variant.name)
        station=sysopt.LDE.GetSurfaceAt(51)
        base=station.Thickness
        print('ready, nfields=',sysopt.SystemData.Fields.NumberOfFields,'base=',base,flush=True)
        qf=quick_focus(sysopt,Z,station)
        print("quick_focus_nm",qf,flush=True)
        selected=[(k+1,r['field']) for k,r in enumerate(ref) if not args.pilot or k+1 in [1,45,46,52]]
        meta=dict(quick_focus_nm=qf,quick_focus_criterion="RMSWavefront",use_centroid=True,
                  field_count=len(ref),field_weight=1,wavelength_nm=248.338,
                  version="%s.%s.%s"%(app.ZOSMajorVersion,app.ZOSMinorVersion,app.ZOSSPVersion),
                  stop=35,image_surface=52,s51_thickness_mm=base,
                  fit_terms=37,fringe_sampling=2**(args.sampling+4),
                  reference="Chief ray; Fringe ZERN type 0, vertex 0; initial image surface S52")
        output_csv=out/('sweep.csv' if not args.pilot else 'pilot.csv')
        check_csv=out/('convergence.csv' if not args.pilot else 'pilot_convergence.csv')
        metadata_file=out/('metadata.json' if not args.pilot else 'pilot_metadata.json')
        if not args.pilot:
            qf_test={}
            end_positions={}
            with (out/"quick_focus_repeatability.csv").open("w",newline="") as file:
                writer=csv.writer(file)
                writer.writerow(["start_nm","iteration","z_nm"])
                for start_nm in [0,-100,100]:
                    station.Thickness=base+start_nm*1e-6
                    for iteration in range(1,16):
                        tool=sysopt.Tools.OpenQuickFocus()
                        tool.Criterion=Z.Tools.General.QuickFocusCriterion.RMSWavefront
                        tool.UseCentroid=True
                        tool.RunAndWaitForCompletion()
                        tool.Close()
                        z_qf=(station.Thickness-base)*1e6
                        writer.writerow([start_nm,iteration,z_qf])
                        if iteration==1:
                            qf_test[str(start_nm)]=z_qf
                    end_positions[str(start_nm)]=z_qf
            station.Thickness=base
            assert max(end_positions.values())-min(end_positions.values())<0.001
            meta["quick_focus_first_call_by_start_nm"]=qf_test
            meta["quick_focus_converged_nm"]=end_positions["0"]
            meta["quick_focus_iterations"]=15
            meta["quick_focus_converged_range_nm"]=max(end_positions.values())-min(end_positions.values())
        metadata_file.write_text(json.dumps(meta,indent=2),encoding='utf-8')
        with output_csv.open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f); writer.writerow(HEAD)
            rows=merit_block(sysopt,Z,selected,args.sampling)
            print("native merit rows prepared",sysopt.MFE.NumberOfOperands,flush=True)
            for z in ([0,-100,100] if args.pilot else [0,-5,5,-20,20,-100,100]):
                sample(sysopt,rows,station,base,z,writer)
                f.flush()
        with check_csv.open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f); writer.writerow(HEAD)
            ck=[(i+1,ref[i]['field']) for i in (0,19,45,51)]
            rows=merit_block(sysopt,Z,ck,args.sampling+1)
            for z in [-100,0,100]:
                sample(sysopt,rows,station,base,z,writer)
            if not args.pilot:
                extrema=[(k,ref[k-1]['field']) for k in (81,40,48,49)]
                rows=merit_block(sysopt,Z,extrema,args.sampling+1)
                for z in [-10,0,10]:
                    sample(sysopt,rows,station,base,z,writer)
        print("elapsed seconds",time.perf_counter()-t,flush=True)
    finally:
        app.CloseApplication()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    p.add_argument("--sampling",type=int,default=3)
    run(p.parse_args())
