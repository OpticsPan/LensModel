"""Evaluate a supplied, already-frozen lens architecture on the common Table 3 MC panel."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
from prepare_cases import HERE, GENERATED, CASES, LOCK, PROTOCOL, main as prepare, verify_lock, sha


def numerics(z,xy,active,dest):
    import benchmark_kernel as b
    model=b.Model()
    if not b.feasible(z,xy) or model.ranks(z,xy)!=(6,3,3):
        raise ValueError('This mount violates the v1 mechanical rules or offline rank requirement (6,3,3).')
    if len(active)!=4 or len(set(active))!=4 or not set(active)<=set(z):
        raise ValueError('Supply four distinct online Z mounts belonging to the offline Z set.')
    with np.load(CASES,allow_pickle=False) as cases:
        ids,initial,drift=[cases[k] for k in ('ids','initial_wave','drift_wave')]
    assert ids.tolist()==list(range(8001,8501))
    u,post,off=model.control(initial,z,xy)
    cols=model.cfg_for(z,xy)[0]
    archive=dict(z=np.asarray(z),xy=np.asarray(xy),ids=ids,cols=cols,u=u,post=post,metrics=off,drift_wave=drift)
    online=b.OnlineCase(archive,model.s,model.G,b.LIMITS)
    if online.axial_rank(active)[0]!=6:
        raise ValueError('This quartet has deficient online axial calibration rank.')
    score=online.record(active,save=dest/'online_commands.npz')
    np.savez_compressed(dest/'offline_commands.npz',ids=ids,cols=cols,commands=u)
    with np.load(dest/'online_commands.npz') as data:
        final,pre,ok,offpass,chain=[data[k] for k in
            ('post_online_metrics_nm','initial_online_metrics_nm','wafer_focus_reached','offline_pass','chain_pass')]
        end=data['final']
    np.testing.assert_array_equal(chain,offpass & np.all(final<=b.LIMITS,axis=1) & ok)
    initial_score=model.grade(initial,np.zeros(len(ids)))*b.LIMITS
    offstroke=b.stroke(u,z,xy).max(axis=1)
    # The position columns in the online archive are RS, four lens Z, wavelength, WS-Z.
    onstroke=(abs(end)/b.ACTUATOR_LIMITS).max(axis=1)
    stages=dict(initial=initial_score,offline=off,pre_online=pre,online=final)
    rows=[]
    for i,sample in enumerate(ids):
        row=dict(sample_id=int(sample),offline_pass=int(offpass[i]),chain_pass=int(chain[i]),
                 wafer_focus_reached=int(ok[i]),offline_stroke_ratio=offstroke[i],online_stroke_ratio=onstroke[i])
        row.update({f'{name}_{metric}_nm':arr[i,j] for name,arr in stages.items() for j,metric in enumerate(b.GATES)})
        rows.append(row)
    with (dest/'samples.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    phase={}
    for name,arr in stages.items():
        phase[name]={k:np.percentile(arr,p,axis=0).tolist() for k,p in [('median_nm',50),('p95_nm',95),('p99_nm',99),('max_nm',100)]}
        phase[name]['passed_all_gates']=int(np.all(arr<=b.LIMITS,axis=1).sum())
        phase[name]['fails_per_gate']=(arr>b.LIMITS).sum(axis=0).tolist()
    return dict(phase=phase,offline_stroke_p95=float(np.percentile(offstroke,95)),
                offline_stroke_max=float(offstroke.max()),offline_saturations=int((offstroke>=1-1e-8).sum()),
                online_stroke_max=float(onstroke.max()),**score)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mount',type=Path,help='JSON with winner.z, winner.xy and winner.z4, or offline_z, offline_xy and online_z')
    p.add_argument('--z',nargs='+',type=int)
    p.add_argument('--xy',nargs='+',type=int)
    p.add_argument('--online-z',nargs=4,type=int)
    p.add_argument('--linear-only',action='store_true',help='Compute the linear MC separately from full native verification')
    p.add_argument('--out',type=Path,help='Optional new results directory for this single architecture')
    a=p.parse_args()
    if not LOCK.exists():
        prepare()
    lock=verify_lock()
    meta=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    manifest=json.loads((HERE/'kernel_manifest.json').read_text(encoding='utf-8'))
    for name,epoch in manifest['files'].items():
        if sha(HERE/name)!=epoch:
            raise ValueError('Kernel input hash mismatch for '+name)
    if a.mount:
        if any(x is not None for x in (a.z,a.xy,a.online_z)):
            p.error('Use one mount input format per run')
        raw=json.loads(a.mount.read_text(encoding='utf-8-sig'))
        if 'winner' in raw:
            w=raw['winner']; groups=[w[k] for k in ('z','xy','z4')]
        else:
            groups=[raw[k] for k in ('offline_z','offline_xy','online_z')]
    else:
        if any(x is None for x in (a.z,a.xy,a.online_z)):
            p.error('Provide --mount or all of --z, --xy, --online-z')
        groups=(a.z,a.xy,a.online_z)
    if any(type(i) is not int for g in groups for i in g):
        raise ValueError('Lens IDs must be integer numbers')
    z,xy,active=[tuple(sorted(g)) for g in groups]
    code=lambda g:'-'.join(map(str,g))
    key='z'+code(z)+'_xy'+code(xy)
    name=key+'_active'+code(active)
    dest=(a.out or GENERATED/'evaluations'/name).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    identity=dict(protocol_id=lock['protocol_id'],benchmark_sha256=lock['benchmark_sha256'],
                  offline_z=list(z),offline_xy=list(xy),online_z=list(active))
    current=dest/'summary.json'
    if current.exists():
        previous=json.loads(current.read_text(encoding='utf-8'))
        if any(previous[k]!=v for k,v in identity.items()):
            raise ValueError('This output directory belongs to a different architecture or benchmark.')
    # Publish a summary last, so an incomplete diagnostic run cannot count as a completed evaluation.
    with tempfile.TemporaryDirectory(dir=dest,prefix='staging_') as temp:
        stage=Path(temp)
        score=numerics(z,xy,active,stage)
        critical=0.95
        summary=dict(**identity,**score,frames=len(z)+len(xy),metrics_order=['NCE','IPD','RMS','AST'],
                     limits_nm=meta['gates_nm'],qualified_linear=bool(min(score['chain_L95'],score['conditional_L95'])>=critical),
                     native_status='pending',numerical_environment={k:manifest[k] for k in ('python','numpy','scipy')})
        job=dict(spec_nm=meta['gates_nm'],winner=dict(key=key,z=z,xy=xy,z4=active))
        (stage/'mount.json').write_text(json.dumps(job,indent=2),encoding='utf-8')
        if not a.linear_only:
            subprocess.run([sys.executable,'-B',str(HERE/'native_benchmark.py'),'--mount',str(stage/'mount.json'),
                            '--out',str(dest/'native')],check=True)
            native=json.loads((dest/'native/summary.json').read_text(encoding='utf-8'))
            assert native['offline_z']==list(z) and native['offline_xy']==list(xy) and native['online_z']==list(active)
            summary['native_status']='completed'
            summary['native_counts']={k:[v['passed'],v['n']] for k,v in native['groups'].items()}
            summary['all_native_pass']=all(a==n for a,n in summary['native_counts'].values())
        # A full report already present in the folder remains the authoritative result.
        if current.exists() and a.linear_only and previous.get('native_status')=='completed':
            print(f'Full result already available in {dest}',flush=True)
            return
        for file in stage.iterdir():
            file.replace(dest/file.name)
        (dest/'benchmark_lock.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
        tmp=dest/'summary.tmp'
        tmp.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        tmp.replace(current)
        print(f'{name}: offline {score["offline_pass"]}/{score["n"]}; chain {score["offline_and_online_pass"]}/{score["n"]}; {dest}',flush=True)


if __name__=='__main__':
    main()
