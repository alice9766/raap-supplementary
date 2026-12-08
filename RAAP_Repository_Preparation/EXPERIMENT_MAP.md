# Experiment and output map

This map uses the table and figure numbers in the main paper and the computational supplement. The supplement contains Sections A–H, Tables S1–S8, and Figures S1–S3. Original code, saved-file, and figure filenames retain their original names.

## Main text

| Paper location | Result | Saved inputs / implementation |
|---|---|---|
| Table 3; computational supplement, Section A | Experiment settings, replications, and sample splits | `engine/work/raap_ecra_revision_v1/configs/`, `protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv`, `protocol/FINAL_EVALUATION_RISK_SEED_PLAN.csv`; baseline model configuration under `engine/work/raap_readonly/RAAP_Reproducible_Project_Package_v1.0/code/src/ecr_raap/` |
| Table 4, Panel A | Relative gains from reputation weighting, allowance differentiation, and both | `extensions/consistency/data/economic_results.csv`, `task=headline`; `tools/reproduce_reference_records.py` |
| Table 4, Panel B | One-level, at most two-level, and full RAAP comparisons | Same file and task; policy classes `reputation_uniform`, `up_to_two_levels`, `RAAP`; same tool |
| Table 5; Table S1 | Buyer surplus, total net value, and outcomes by reputation group | `extensions/consistency/data/economic_results.csv` and `buyer_incidence_seed_level.csv` |
| Table 6; Table S6 | RAAP, all-rank hard budget, and buyer-cap hard budget | `experiments/buyer_cap/hardcap/results/`; `tools/reproduce_institution_records.py` |
| Section 6.5; Table S7 | Buyer self-selection menus | `extensions/menu_posted_inclusion/corrected_menu_seed_results.csv`, `corrected_menu_summary.csv`, `corrected_menu_policies.json`; the overlay reconstruction is `reproduce_menu_inclusion.py` |

## Computational supplement

| Section / table | Result | Inputs and code |
|---|---|---|
| Section B | Exact allowance optimization; 61-to-121 and selected 121-to-241 grid checks | `extensions/minimal_compute/refinement_independent_seed_results.csv`, `targeted_241_independent_seed_results.csv`, `new_cap_solver_checks.csv`; `engine/work/raap_ecra_revision_v1/code/` |
| Section B | Reputation-weighting parameter range extension | `experiments/kappa_extension/results/economic_records.csv`, `risk_records.csv`, `protocol.json`; code under the same experiment directory |
| Section C; Table S1 | Reference policies and buyer outcomes | `extensions/consistency/data/c1_refined121_seed_policy_results.csv`, `economic_results.csv`, and `buyer_incidence_seed_level.csv` |
| Section D.1; Figure 4 | Market size and mean-matched value dispersion | `economic_results.csv`, `task=e3_external`; `paper_assets/figure_inputs/figure4_current_e3.csv` |
| Section D.2; Table S2 | Commitment budget | `economic_results.csv`, `task=campaign_a`, relevant budget and exposure-price cells |
| Section D.3; Table S3 | Common shocks and joint-distribution calibration | `economic_results.csv`, `task=common_shock`; `risk_results.csv`, `risk_family=common_shock_correlation_aware` |
| Section E.1; Figures S1–S2 | Exposure price and allocation gains | `economic_results.csv`, `task=campaign_a`; `paper_assets/figure_inputs/figure3_configuration_regions.csv` and `paper_assets/figure_inputs/figure_D1_policy_differences.csv` |
| Section E.2 | Score noise and event information | `economic_results.csv`, `task=score_quality`; `frozen_score_and_curvature_policies.json` |
| Section E.3; Table S4 | Scoring forms and exposure curvature | Headline `exposure_subtracted` records; `curvature_current_seed_results.csv` and `curvature_current_summary.csv` |
| Section E.4; Figure S3 | Excess price and minimum allowance | `economic_results.csv`, `task=g3_capacity`; `paper_assets/figure_inputs/figure_D2_capacity_controls.csv` |
| Section E.5; Table S5 | Allowance cap of 3 versus 6 | `extensions/minimal_compute/upper_bound_seed_results.csv` and `upper_bound_summary.csv`; `code/run_upper_bound.py` |
| Section F; Table S6 | Buyer-cap mechanism, payments, and paired institutional results | `experiments/buyer_cap/hardcap/run_k_cap.py`, `results/selected/`, `results/evaluation/`, and result CSVs |
| Section G; Table S7 | Menu construction, search, and selected outcomes | `engine/work/raap_ecra_revision_v1/results/c2/`; final `extensions/menu_posted_inclusion/` overlay |
| Section H; Table S8 | Independent risk evaluation | Sources below; retain each evaluation family's stated size and confidence level |

Unless a path including a directory is shown, data filenames in the computational supplement table are in `extensions/consistency/data/`.

### Risk families

- **Reference policies:** `extensions/menu_posted_inclusion/corrected_headline_risk_results.csv` supplies the final 240-slot family, including the menu overlay.
- **Common shocks and excess-price/minimum-allowance checks:** `extensions/consistency/data/risk_results.csv`, selected by `risk_family`.
- **Allowance cap:** `extensions/minimal_compute/upper_bound_seed_results.csv`, using its `risk_*` fields.
- **Institutional comparison:** `experiments/institution_risk60/records/RAAP_Institution_Risk_60.csv`, with its 60-policy simultaneous family.
- **Reputation-weighting parameter extension:** `experiments/kappa_extension/results/risk_records.csv`, with its separately defined family.

Do not pool the families and recompute a different multiplicity adjustment. The reported exceedance frequencies, pointwise bounds, and simultaneous bounds use different quantities by design.

## Figures

The final PDFs are in `paper_assets/figures/`; exact input copies are in `paper_assets/figure_inputs/`.

| Figure | PDF filename | Input filename |
|---|---|---|
| 2 | `fig2.pdf` | `figure2_selected_policies.csv`, `figure2_policy_summary.csv` |
| 3 | `fig3.pdf` | `figure3_objective_channels.csv` |
| 4 | `fig4.pdf` | `figure4_current_e3.csv` |
| S1 | `figD1.pdf` | `figure3_configuration_regions.csv` |
| S2 | `figD2.pdf` | `figure_D1_policy_differences.csv` |
| S3 | `figD3.pdf` | `paper_assets/figure_inputs/figure_D2_capacity_controls.csv` |

Figure 1 is the mechanism timing diagram defined in the manuscript's LaTeX, not a numerical plot. The old `upper_bound` prefix means the **allowance cap** experiment; it does not denote a comparison against an unrestricted optimal mechanism.
