"""Complete only missing groups under the already executed, immutable protocol."""
from __future__ import annotations
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import run_k_cap as engine

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--package-root',required=True)
    ap.add_argument('--output-root',required=True)
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    package=Path(args.package_root).resolve();out=Path(args.output_root).resolve()
    protocol=engine.read(out/'PROTOCOL.json')
    script=Path(engine.__file__).resolve()
    assert sha(script)==protocol['script_sha256'],'Algorithm differs from frozen run'
    assert protocol['run_target_count']==60
    for source in protocol['inputs']:
        assert sha(package/source['path'])==source['sha256'],source['path']
    engine.initialize(str(package))
    pairs=engine.source_rows();assert len(pairs)==60
    plan=pd.read_csv(engine.REV/'protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv')
    checkpoint_files=list((out/'selected').glob('*.json'))+list((out/'evaluation').glob('*.json'))
    before={str(p.relative_to(out)):sha(p) for p in checkpoint_files}
    expected=set();missing=[];selection_count=0;completed_count=0
    for h,c in pairs:
        rho=float(h['rho']);root=int(h['root_seed']);name=f'rho_{rho:+.1f}_root_{root}.json'
        expected.add(name)
        sp=out/'selected'/name;ep=out/'evaluation'/name
        if sp.exists():
            s=engine.read(sp)
            assert s['root_seed']==root and s['rho']==rho
            assert s['fit_seed']==h['fit_seed'] and s['selection_seed']==h['selection_seed']
            assert s['archived_fit_hash']==h['fit_hash'] and s['archived_selection_hash']==h['selection_hash']
            assert s['fit_markets']==800 and s['selection_markets']==1800
            assert not s['evaluation_started']
            selection_count+=1
        if ep.exists():
            assert sp.exists()
            e=engine.read(ep);assert e['root_seed']==root and e['rho']==rho
            assert len(e['metrics'])==4 and len(e['risk'])==4
            assert set(r['mechanism'] for r in e['metrics'])=={
                'original_raap','original_full_positive_hardcap','truncated_raap','admission_limited_hardcap'}
            target=plan[(plan.task=='hard_cap')&(plan.root_seed==root)&(plan.rho==rho)].iloc[0]
            assert all(int(r['sample_seed'])==int(target.seed) and int(r['confirmation_markets'])==2400 for r in e['metrics'])
            assert all(int(r['trials'])==50000 for r in e['risk'])
            assert float(e['archived_baseline_max_error'])<1e-9
            completed_count+=1
        else: missing.append((h,c))
    assert all(p.name in expected for p in checkpoint_files)
    receipt={'protocol_id':protocol['id'],'algorithm_sha256':sha(script),
             'existing_selection_groups':selection_count,'existing_complete_evaluation_groups':completed_count,
             'missing_evaluation_groups':len(missing),
             'cached_checkpoint_sha256_before':before,
             'algorithm_candidates_seeds_and_selection_rules_changed':False,
             'pilot_root_summary_files_used_as_inputs':False,
             'bytecode_writes_disabled':True}
    engine.write(out/'resume_receipt_started.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='cached_checkpoint_sha256_before'}),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(engine.worker,str(package),str(out),h,c,False) for h,c in missing]
        for i,f in enumerate(as_completed(futures),1):
            print(json.dumps({'newly_completed':i,'missing_at_start':len(missing),**f.result()}),flush=True)
    after={key:sha(out/key) for key in before}
    assert after==before,'Existing checkpoint bytes changed'
    assert len(list((out/'selected').glob('*.json')))==60
    assert len(list((out/'evaluation').glob('*.json')))==60
    engine.summarize(out)
    receipt.update({'completed_selection_groups':60,'completed_evaluation_groups':60,
                    'preexisting_checkpoints_unchanged':True,'complete':True})
    engine.write(out/'resume_receipt_completed.json',receipt)

if __name__=='__main__':main()
