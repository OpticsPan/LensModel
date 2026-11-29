"""Archive common random numbers, physical errors and drift before testing any layout."""
import hashlib
import json
from pathlib import Path
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
GENERATED=Path(os.environ.get('TABLE3_RUN_DIR',str(HERE/'run'))).resolve()
LOCK=GENERATED/'benchmark_lock.json'
CASES=GENERATED/'cases_500.npz'
# Historical v1 includes a synthetic drift panel. Keep its byte-identical inputs addressable.
PROTOCOL=HERE/'v1/protocol.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def stamp(entries):
    blob=json.dumps(entries,sort_keys=True,separators=(',',':')).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()


def hashed_input(name):
    if name in ('protocol.json', 'evaluate_frames.py'):
        return HERE/'v1'/name
    return CASES if name=='cases_500.npz' else HERE/name


def verify_lock():
    lock=json.loads(LOCK.read_text(encoding='utf-8'))
    entries=lock['file_sha256']
    for name,epoch in entries.items():
        if sha(hashed_input(name))!=epoch:
            raise ValueError(f'Frozen benchmark input changed: {name}. Create a new benchmark version.')
    if stamp(entries)!=lock['benchmark_sha256']:
        raise ValueError('Invalid protocol fingerprint')
    return lock


def main():
    GENERATED.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        print(verify_lock())
        return
    import benchmark_kernel as bk
    cfg=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    start,stop=cfg['sampling']['independent_assembly_ids']
    ids=np.arange(start,stop+1)
    model=bk.Model()
    poses,figure=map(np.asarray,zip(*(bk.draw(int(i)) for i in ids)))
    ini=model.initial(ids)
    drift=bk.drift(ids)
    raw=poses[:,1:26].reshape(len(ids),125)
    folded=(raw@model.s[:,:,5:130].reshape(-1,125).T).reshape(-1,91,37)
    np.testing.assert_allclose(ini,model.fp[None]+folded+figure[:,None,:]/bk.WAVE0,rtol=1e-12,atol=1e-12)
    assert drift.shape==ini.shape==(500,91,37) and len(np.unique(ids))==500
    expected = json.loads((HERE/'reference/panel_digests.json').read_text(encoding='utf-8'))
    for key,array in dict(ids=ids,mechanical=poses,surface_proxy_opd_nm=figure,drift_wave=drift).items():
        data = np.asarray(array,dtype='<i8' if key=='ids' else '<f8')
        if list(data.shape)!=expected[key]['shape'] or hashlib.sha256(data.tobytes('C')).hexdigest()!=expected[key]['sha256']:
            raise ValueError(f'Draw array {key} does not reproduce the frozen physical samples.')
    temp=CASES.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,ids=ids,mechanical=poses,surface_proxy_opd_nm=figure,initial_wave=ini,drift_wave=drift)
    temp.replace(CASES)
    paths=[PROTOCOL,CASES,HERE/'kernel_manifest.json',HERE/'benchmark_kernel.py',HERE/'native_benchmark.py',hashed_input('evaluate_frames.py')]
    paths.append(HERE/'native_manifest.json')
    entries={p.name:sha(p) for p in paths}
    entries['reference/panel_digests.json']=sha(HERE/'reference/panel_digests.json')
    lock=dict(protocol_id=cfg['id'],benchmark_sha256=stamp(entries),file_sha256=entries,sample_id_range=[start,stop])
    with LOCK.open('x',encoding='utf-8') as f:
        json.dump(lock,f,indent=2)
    print(lock)


if __name__=='__main__':
    main()
