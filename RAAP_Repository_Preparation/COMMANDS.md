# Commands and computation stages

Run commands from the package root. Scientific inputs are preserved under their original relative paths. Write derived files to `generated/` or a separate working copy.

## 1. Saved-record summaries

These commands use archived values and perform no market sampling or policy optimization:

```sh
python tools/reproduce_reference_records.py --root . --output generated/reference_records
python tools/reproduce_institution_records.py --root . --output-dir generated/institution_records
python tools/reproduce_supplement_records.py --root . --output generated/saved_summaries
```

The reference tool writes Table 4 Panel A and Panel B, the underlying paired payoffs, and the independent-environment commitment means. It verifies common sample identifiers before forming the paired differences. Its intervals are pointwise two-sided 95% Student-t intervals. The two-level share is a ratio of mean absolute gains and has no newly added confidence interval.

The institutional tool reconstructs the comparisons underlying Table 6 and Table D.6 and the independent RAAP risk family. Original institution files include the additional `truncated_raap` comparison; keep all archived rows and select the three published regimes when constructing the paper tables.

The supplementary summary tool reconstructs allowance-cap, grid-refinement, and curvature statistics and applies the final menu overlay. It writes derived outputs separately from the archived CSV inputs.

## 2. Additional independent checks on saved records

For the final reputation-weighting parameter range check, point the code to the shared engine directory:

```sh
export RAAP_ENGINE_ROOT="$PWD/engine/work"
python experiments/kappa_extension/code/verify_kappa_outputs_independent.py \
  --results experiments/kappa_extension/results \
  --output-dir generated/kappa_check
```

This check uses saved group records, policies, counts, and recorded source hashes. It does not rerun the search. Use this explicit command with the shared engine layout, rather than the historical shell wrappers that expected a private engine copy beside the experiment.

The original institution risk verifier also supports saved-record checking. Because it writes its validation and summary files into the archive supplied to it, first make a working copy:

```sh
mkdir -p generated
cp -R experiments/institution_risk60 generated/institution_risk60_check
python generated/institution_risk60_check/verify_archive.py \
  --archive generated/institution_risk60_check
```

Omit `--replay-extrema` for the saved-record check. That optional flag reconstructs historical market samples and is a different computation stage.

## 3. Model and search implementations

| Computation | Implementation |
|---|---|
| Market sampling, exposure, allocation, and payment calculations | `engine/work/raap_readonly/RAAP_Reproducible_Project_Package_v1.0/code/src/ecr_raap/` |
| Reference 61/121-point outer searches | `engine/work/raap_ecra_revision_v1/code/run_c1_search_refinement.py`, `run_c1_refined121.py` |
| At most two service levels | `engine/work/raap_ecra_revision_v1/code/run_c3_two_level.py` |
| Parameter experiments and selected 241-point checks | `run_affected_policy_selection.py`, `run_affected_selection_targeted241.py` in the same code directory |
| Final independent economic and risk evaluation | `run_final_economic_evaluation.py`, `run_final_risk_evaluation.py` in the same code directory |
| Menu candidate expansion | `run_c2_menu_cap_expansion.py`; final saved-candidate inclusion is `extensions/menu_posted_inclusion/reproduce_menu_inclusion.py` |
| Allowance-cap experiment | `extensions/minimal_compute/code/run_upper_bound.py` |
| Buyer-cap institution | `experiments/buyer_cap/hardcap/run_k_cap.py` |
| Wider reputation-weighting parameter range | `experiments/kappa_extension/code/run_kappa_extension.py` |

Fresh execution generates market samples, runs optimization, and can take substantially longer than summary reconstruction. It requires the original experiment configuration and protocol prerequisites. The full fresh-execution workflow has not been validated end to end in this preparation distribution. The quick commands in sections 1 and 2 are the supported starting point for checking reported results.

Several archived fresh-execution drivers additionally require protocol and activation files that were not present in the recovered archives, including `FINAL_SHARED_EVALUATION_PROTOCOL.json` and `FINAL_SHARED_EVALUATION_ACTIVATION.json`. Those legacy entry points are not ready to run as-is in this preparation copy. The saved-record commands above do not depend on those missing files.

Retain the published seed plans and the separation between construction, selection, confirmation, and risk evaluation. Cached results are inputs or reusable checkpoints depending on the stage; deleting them indiscriminately is not a reliable way to request a complete rerun.

## 4. Figures

Final figures and their inputs are supplied under `paper_assets/`. Regenerate the six numerical figures with:

```sh
python scripts/generate_paper_figures.py --root . --output-dir generated/figures
```

This entry reads the saved reference and economic records, reconstructs displayed means and intervals, and applies the final English labels before saving. It does not sample markets or search for policies. The original plotting implementation remains available as `scripts/generate_figures.py`; use the new entry for the final terminology and the current six numerical figures. Figure 1 is defined in the manuscript LaTeX.
