"""Independently verify the archived 60-policy risk family and exact bounds.

Default verification uses frozen records and binomial counts only. Optional
--replay-extrema regenerates three *historical* risk samples with original seeds.
It does not select policies, generate new independent experiments, or overwrite
historical observations.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform, sys, time
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import beta

def load_rows(p):
    with Path(p).open(newline="", encoding="utf-8") as f: return list(csv.DictReader(f))

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save_json(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")

def yes(value): return str(value).lower() == "true"

def close(a,b,atol=5e-14):
    assert math.isclose(float(a),float(b),rel_tol=0.,abs_tol=atol),(a,b)

def seed(root,rho):
    payload=f"{root}|raap-ecr-kcap-v1|risk|{rho:+.1f}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],"big") % 2**32

def cp_upper(k,n,confidence):
    return 1. if k == n else float(beta.ppf(confidence,k+1,n-k))

def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--replay-extrema",action="store_true")
    a=p.parse_args(); d=a.archive
    r=load_rows(d/"records/RAAP_Institution_Risk_60.csv")
    raw=load_rows(d/"original/risk_results.csv")
    e=load_rows(d/"original/economic_results.csv")
    policy_doc=json.loads((d/"records/RAAP_Institution_Policies_60.json").read_text())
    policies={x["policy_id"]:x for x in policy_doc["records"]}
    raw60=[x for x in raw if x["mechanism"]=="original_raap"]
    assert len(r)==len(policies)==len(raw60)==60
    raw_index={(float(x["rho"]),int(x["root_seed"])):x for x in raw60}
    economic={(float(x["rho"]),int(x["root_seed"])):x for x in e if x["mechanism"]=="original_raap"}
    assert len(raw_index)==len(economic)==60
    pids=set(); risk_seeds=set(); risk_hashes=set(); all_nonsampling_seeds=set()
    cp_errors=[]; point_errors=[]; stage_disjoint=[]
    for x in r:
        k=(float(x["rho"]),int(x["root_seed"])); orig=raw_index[k]; econ=economic[k]
        policy=policies[x["policy_id"]]["source_record"]
        assert x["policy_id"] not in pids;pids.add(x["policy_id"])
        assert x["original_frozen_policy_hash"]==policy["final_policy_hash"]==policy["final_policy"]["policy_hash"]
        assert x["mechanism"]=="original_raap" and x["risk_family_id"]=="institution_raap_60"
        assert int(x["risk_markets"])==int(orig["trials"])==50000
        assert int(x["family_size"])==60 and float(x["family_confidence"])==.95
        assert float(x["capacity"])==12. and float(x["epsilon"])==.05
        close(x["per_policy_error"],.05/60)
        close(x["adjusted_per_policy_confidence"],1-.05/60)
        assert int(x["risk_seed"])==int(orig["risk_seed"])==seed(k[1],k[0])
        assert x["risk_sample_hash"]==orig["sample_hash"]
        assert int(x["original_risk_csv_line"])>=2
        assert raw[int(x["original_risk_csv_line"])-2]==orig
        assert int(x["violation_count"])==int(orig["violation_count"])
        kk=int(x["violation_count"]); n=int(x["risk_markets"])
        close(x["empirical_frequency"],kk/n)
        u=cp_upper(kk,n,1-.05/60); point=cp_upper(kk,n,.95)
        close(x["simultaneous_95_upper"],u);close(orig["familywise_upper"],u)
        close(x["pointwise_95_upper"],point);close(orig["pointwise_upper"],point)
        assert yes(x["simultaneous_pass"])==yes(orig["familywise_verified"])==(u<=.05)
        assert yes(x["pointwise_pass"])==yes(orig["pointwise_verified"])==(point<=.05)
        cp_errors.append(abs(float(x["simultaneous_95_upper"])-u))
        point_errors.append(abs(float(x["pointwise_95_upper"])-point))
        for field in ("kappa","reserve"):close(x[field],policy["final_policy"][field]);close(x[field],econ[field])
        assert json.loads(x["quota_json"])==policy["final_policy"]["quota"]==json.loads(econ["quota_json"])
        behavior={v:policy["final_policy"][v] for v in ("kappa","reserve","quota")}
        bh=hashlib.sha256(json.dumps(behavior,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert x["behavior_sha256"]==bh==policies[x["policy_id"]]["behavior_sha256"]
        for stage in ("fit","selection"):
            assert int(x[stage+"_seed"])==policy[stage+"_seed"]
            assert x[stage+"_sample_hash"]==policy[stage+"_hash"]
        assert x["economic_seed"]==econ["sample_seed"] and x["economic_sample_hash"]==econ["sample_hash"]
        assert yes(x["economic_repetition_retained"])
        # Verify the CSV record against its originally written evaluation JSON.
        check=json.loads((d/x["original_checkpoint"]).read_text())
        assert check["root_seed"]==k[1] and check["rho"]==k[0]
        jr=next(z for z in check["risk"] if z["mechanism"]=="original_raap")
        je=next(z for z in check["metrics"] if z["mechanism"]=="original_raap")
        for name,val in orig.items():
            if isinstance(jr[name],bool):assert jr[name]==yes(val)
            elif isinstance(jr[name],(int,float)):close(jr[name],val)
            else: assert str(jr[name])==val
        for field in ("kappa","reserve","R","L","O_C","J","mean_commitment","mean_admission"):
            close(je[field],econ[field])
        seeds=[int(x[z+"_seed"]) for z in ("fit","selection","economic","risk")]
        assert len(set(seeds))==4
        assert len(set(x[z+"_sample_hash"] for z in ("fit","selection","economic","risk")))==4
        all_nonsampling_seeds.update(seeds[:3]);risk_seeds.add(seeds[3]);risk_hashes.add(x["risk_sample_hash"])
    assert len(risk_seeds)==len(risk_hashes)==60
    assert not (risk_seeds & all_nonsampling_seeds)
    provenance=json.loads((d/"provenance.json").read_text())
    assert digest(d/"original/run_k_cap.py")==provenance["historical_script_sha256"]
    for file in provenance["replay_engine_files"]:assert digest(d/file["archive_path"])==file["sha256"]
    expected={-.4:(20,2183),0.:(20,2244),.4:(19,2387)}
    summaries=[]; extreme_rows=[]
    for rho in [-.4,0.,.4]:
        group=[x for x in r if float(x["rho"])==rho]
        assert len(group)==20 and {int(x["root_seed"]) for x in group}==set(range(2026071201,2026071221))
        passed=sum(yes(x["simultaneous_pass"]) for x in group)
        maxrow=max(group,key=lambda x:int(x["violation_count"]))
        assert (passed,int(maxrow["violation_count"]))==expected[rho]
        extreme_rows.append(maxrow)
        summaries.append({"environment":group[0]["environment"],"environment_cn":group[0]["environment_cn"],"rho":rho,
          "policies":20,"simultaneous_passes":passed,"risk_markets_per_policy":50000,"family_size":60,
          "maximum_violation_count":int(maxrow["violation_count"]),"maximum_frequency_percent":100*float(maxrow["empirical_frequency"]),
          "maximum_simultaneous_upper_percent":100*float(maxrow["simultaneous_95_upper"]),
          "maximum_root_seed":int(maxrow["root_seed"]),"maximum_risk_seed":int(maxrow["risk_seed"])})
    with (d/"records/RAAP_Institution_Risk_Summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    failures=[{k:x[k] for k in ("policy_id","environment_cn","rho","root_seed","risk_seed","violation_count","risk_markets","empirical_frequency","pointwise_95_upper","simultaneous_95_upper","original_frozen_policy_hash")} for x in r if not yes(x["simultaneous_pass"])]
    assert len(failures)==1
    report={"status":"PASS","verification_date":"2026-12-07","python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
      "records":60,"total_risk_markets":3000000,"formal_family_size":60,"simultaneous_confidence":.95,
      "bonferroni_individual_error":.05/60,"original_csv_json_policy_parameters_seeds_match":True,
      "risk_seed_namespace_matches_all_60":True,"risk_seeds_unique_and_disjoint_from_all_fit_selection_economic_seeds":True,
      "all_60_economic_repetitions_retained":True,"all_60_frequencies_below_5_percent":all(float(x["empirical_frequency"])<.05 for x in r),
      "all_60_pointwise_bounds_below_5_percent":all(yes(x["pointwise_pass"]) for x in r),
      "simultaneous_passes":59,"maximum_cp_recalculation_absolute_error":max(cp_errors),"maximum_pointwise_recalculation_absolute_error":max(point_errors),
      "environment_summaries":summaries,"not_simultaneously_certified":failures,
      "original_240_record_context_is_not_a_240_policy_risk_family":True}
    if a.replay_extrema:
        sys.path.insert(0,str(d/"original/replay_engine"))
        from ecr_raap.config import ModelConfig
        from ecr_raap.environment import sample_markets
        from ecr_raap.e2_risk import streaming_market_hash, exact_risk_record
        cfg=ModelConfig(); replays=[]
        for x in extreme_rows:
            t=time.time(); samples=sample_markets(50000,cfg,float(x["rho"]),int(x["risk_seed"]))
            score=samples.reliability**float(x["kappa"])*samples.valuation
            ordered=np.sort(score,axis=1)[:,::-1]
            loads=(ordered>=float(x["reserve"]))@np.asarray(json.loads(x["quota_json"]),float)
            rr=exact_risk_record(loads,12.,.05,pointwise_confidence=.95,familywise_alpha=.05,family_size=60)
            assert rr["violation_count"]==int(x["violation_count"])
            close(rr["familywise_upper"],x["simultaneous_95_upper"])
            for field in ("mean_positive_excess","mean_unconditional_excess","maximum_excess","maximum_load"):close(rr[field],x[field],2e-12)
            sh=streaming_market_hash(samples)
            replays.append({"policy_id":x["policy_id"],"root_seed":int(x["root_seed"]),"rho":float(x["rho"]),"risk_seed":int(x["risk_seed"]),
              "violation_count":rr["violation_count"],"matches_historical_count_and_risk_metrics":True,
              "historical_sample_hash":x["risk_sample_hash"],"replayed_sample_hash":sh,"sample_hash_byte_identical":sh==x["risk_sample_hash"],"seconds":time.time()-t})
            print(json.dumps({"historical_replay_complete":x["policy_id"],"count_matches":True,"hash_matches":sh==x["risk_sample_hash"]}),flush=True)
        report["historical_extrema_replays"]=replays
        report["replay_scope"]="One maximum-risk policy per environment, including the sole non-certified policy; original seeds and policies; no new experiment"
    save_json(d/"validation.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
