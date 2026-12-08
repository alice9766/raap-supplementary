# Seed plan and data flow

## Baseline namespaces

The baseline experiments use ten root seeds, `2026071201` through `2026071210`, listed in `configs/seeds/root_seeds.csv` and mirrored in `seeds/root_seeds.csv`. Deterministic tagged streams are derived in `code/src/ecr_raap/splits.py`.

For each root, the standard design separates:

1. `fit`, used to estimate policy-selection quantities;
2. `holdout` or `selection`, used to compare candidate policies;
3. `confirm`, used only after policy selection;
4. `risk`, used in separate chance-constraint verification where specified.

The reference sample sizes are 800 fit markets, 1,800 selection markets, and 2,400 confirmation markets per root. Exact overrides are stored in the campaign configurations and protocol locks.

## Common random numbers

Within a configured comparison, policy classes use common random numbers so paired differences are evaluated on the same market realizations. Streams remain separated across stages and roots. The allocation rules are declared in `configs/sampling.json` and implemented by the sampling and split modules.

## Risk verification

The certification protocol uses 50,000 risk markets per selected target. Its seeds are listed in `configs/seeds/certification_seed_plan.csv` and mirrored in `seeds/certification_seed_plan.csv`. The verification family uses exact Clopper–Pearson upper bounds with the recorded Bonferroni adjustment. Risk samples are not used to select the policies they evaluate.

## Revision experiments

The validated revision experiments carry self-contained seed and data-flow records:

- E1 hard cap: `results/current/revision_evidence/RAAP_E1_Hard_Cap_Evidence_v1.0/validated_run_20260909_02/SEED_PLAN.csv`;
- E2 common shock: `results/current/revision_evidence/RAAP_E2_Common_Shock_Evidence_v1.0/validated_run_20260909_01/SEED_PLAN.csv`;
- E3 external robustness: `results/current/revision_evidence/RAAP_E3_External_Robustness_Evidence_v1.0/validated_run_20260909_02/SEED_PLAN.csv`.

Each directory also contains its configuration, protocol lock, source hashes, sample hashes, run manifest, and validation result. E1 and E3 retain earlier failed runs separately. Those runs are provenance records and do not contribute to the approved estimates.

## Data-flow summary

```text
root seed and tagged namespace
    -> fit sample
       -> fitted distribution and candidate construction
    -> selection sample
       -> feasibility screen and frozen policy choice
    -> confirmation sample
       -> objective, buyer, and allocation estimates
    -> independent risk sample where required
       -> violation estimate and upper confidence bound
    -> seed-level CSV
       -> paired reaggregation and simultaneous intervals
    -> table and figure input
       -> manuscript display and claims-to-evidence map
```

The default reproduction begins at the saved seed-level and display-input stages. It does not redraw fit, selection, confirmation, or risk samples.

## Future final evaluation seeds

No separately reserved unused and unseen seed pool was located in the approved materials. None has been fabricated for this release. Before any new final confirmation or risk evaluation, create a new documented namespace, specify the number of roots and markets, register the derivation rule without running the evaluation, and obtain approval. The new samples must not be inspected during policy selection or tuning.
