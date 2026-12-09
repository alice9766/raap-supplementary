# Commands and computation stages

Run commands from the package root. Scientific inputs are preserved under their original relative paths. Write derived files to `generated/` or a separate working copy.

## 1. Saved-record summaries

These commands use archived values and perform no market sampling or policy optimization:

```sh
python tools/reproduce_reference_records.py --root . --output generated/reference_records
python tools/reproduce_institution_records.py --root . --output-dir generated/institution_records
python tools/reproduce_supplement_records.py --root . --output generated/saved_summaries
```

The reference tool writes the numerical results for Figure 4 and Table S9 (historical output filenames `table4_panel_a.csv` and `table4_panel_b.csv`), the underlying paired payoffs, and the independent-environment commitment means. It verifies common sample identifiers before forming the paired differences. Its intervals are pointwise two-sided 95% Student-t intervals. The two-level share is the ratio of mean gains in payoff units, each measured relative to the one-level (reputation-uniform) policy. No confidence interval is reported for that share.

The institutional tool reconstructs the comparisons underlying Figure 8 and Tables S6 and S11 and the independent RAAP risk family. Original institution files include the additional `truncated_raap` comparison; keep all archived rows and select the three published regimes when constructing the current figures and tables. Historical output filenames such as `table6_D6_means.csv` are retained.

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

For the independent 60-policy institution risk family, use `tools/reproduce_institution_records.py` in Section 1. It recomputes the reported exact binomial bounds and checks the retained policy and pairing records. The historical `experiments/institution_risk60/verify_archive.py` is retained for provenance, but its required `provenance.json` is absent from this distribution; it is not a supported standalone command here. Its optional `--replay-extrema` mode is a separate historical sample replay.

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

The eleven approved vector figures (Figures 1–8 and S1–S3) are in `paper_assets/figures/`. Figures 1 and 2 are schematic diagrams. The data map in `EXPERIMENT_MAP.md` identifies the inputs for the remaining figures.

Reconstruct the seven additional numerical input CSVs for the current figure layout and the seven original plot input tables:

```sh
python tools/reproduce_final_figure_inputs.py --root . --output-dir generated/final_figure_inputs
python scripts/generate_paper_figures.py --root . --output-dir generated/legacy_figures
```

The second command renders six historical-layout previews (old output names `fig2`, `fig3`, `fig4`, `figD1`, `figD2`, `figD3`) and checks their reconstructed source tables against the retained inputs. These correspond to current Figures 3, 5, 7, S1, S2 and S3, respectively; the preview layouts are not the approved current PDF layouts. Neither command samples markets or searches for policies.

For previews of the current supplementary figure scripts, use an existing separate output directory and explicitly set the input/output folders (both must end with `/`):

```sh
mkdir -p generated/supplement_figure_previews
export CS_PLUGINS=/nonexistent
export MPLBACKEND=Agg
export RAAP_FIG_DATA="$PWD/paper_assets/figure_inputs/"
export RAAP_FIG_OUT="$PWD/generated/supplement_figure_previews/"
python paper_assets/figure_sources/code/FigS1.py
python paper_assets/figure_sources/code/FigS2.py
python paper_assets/figure_sources/code/FigS3.py
```

The original typography helper is not included. The scripts fall back to default Matplotlib style and their fallback `render_check` does not perform visual inspection. Exact regeneration of the approved typography and all current main-text layouts is not established by these commands. Retain the approved PDF assets unchanged.
