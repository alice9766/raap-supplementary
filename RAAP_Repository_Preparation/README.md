# RAAP: code and computational records

Materials for **Reputation-adjusted allocation and pricing of API call allowances under the provider's commitment budget risk**.

This preparation distribution contains the computational supplement in PDF format, scientific computation code, experiment configurations, selected policies, replication-level results, and figure inputs. The manuscript and theoretical proofs in Appendices A–C are prepared for journal submission and are not included in this repository.

## Reproduce the reported summaries

Use Python and the scientific dependencies listed in `requirements.txt`. The archived workflows used Python 3.12. From the package root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python tools/reproduce_reference_records.py --root . --output generated/reference_records
python tools/reproduce_institution_records.py --root . --output-dir generated/institution_records
python tools/reproduce_supplement_records.py --root . --output generated/saved_summaries
```

These commands use saved records. They do not generate market samples or search for new policies. They write derived CSV files to `generated/` and leave the archived inputs unchanged. The first command reconstructs the numerical results for Figure 4 and Table S9, including the two-level shares, and the commitment means displayed as 8.76 and 8.77. The second reconstructs Figure 8, Tables S6 and S11, and the independent 60-policy risk family. The third reconstructs the allowance-cap, grid-refinement, curvature, and final menu summaries from their saved records.

To reconstruct the additional figure inputs for the current manuscript and regenerate six historical-layout previews from the saved records:

```sh
python tools/reproduce_final_figure_inputs.py --root . --output-dir generated/final_figure_inputs
python scripts/generate_paper_figures.py --root . --output-dir generated/legacy_figures
```

The eleven approved PDF figures are supplied unchanged. The legacy entry produces earlier layouts, not the current approved PDFs. Supplementary plotting sources and their typography dependency are documented under `paper_assets/figure_sources/`.

See [EXPERIMENT_MAP.md](EXPERIMENT_MAP.md) for the correspondence with the current paper and [COMMANDS.md](COMMANDS.md) for additional checks and computation entry points.

## Package layout

| Path | Contents |
|---|---|
| `documentation/RAAP_Computational_Supplement.pdf` | Computational methods and supplementary results; Sections A–I, Tables S1–S11, and Figures S1–S3 |
| `tools/` | Small commands that reconstruct reported summaries from saved records |
| `extensions/consistency/data/` | Common confirmation records, buyer outcomes, policy records, and figure inputs |
| `extensions/menu_posted_inclusion/` | Final menu records after inclusion of the separately optimized posted candidate |
| `extensions/minimal_compute/` | Allowance-cap and search-refinement records and code |
| `experiments/buyer_cap/` | Buyer-cap hard budget implementation and paired institutional comparisons |
| `experiments/institution_risk60/` | Independent risk evaluation for the 60 RAAP policies in the institutional comparison |
| `experiments/kappa_extension/` | Widened reputation-weighting parameter domain: final policies and economic/risk records |
| `engine/work/` | Shared original model, optimization, sampling, and evaluation modules; configurations and seed plans |
| `paper_assets/figures/` | Eight main-text and three supplementary approved figure PDFs |
| `paper_assets/figure_inputs/` | Original and additional saved-record-derived numerical inputs |
| `paper_assets/figure_sources/` | Three supplementary plotting scripts and a dependency disclosure |

## Interpreting the records

Relative payoff gains are calculated within each replication before averaging. The two-level share in Figure 4(c) and Table S9 is the ratio of mean gains in payoff units, each measured relative to the one-level (reputation-uniform) policy. It is not a fraction of total RAAP payoff. Paired comparisons retain their common sample identifiers and hashes.

The reference comparisons use ten replications per environment. The institutional comparison uses twenty. For example, the independent-environment RAAP mean commitment is 8.764958333333333 in the reference records and 8.765510416666666 in the institutional records; their two-decimal displays are 8.76 and 8.77.

The final menu records in `extensions/menu_posted_inclusion/` supersede the corresponding legacy headline menu slots. Other policy records retain their original values. Fields and algorithm identifiers in archived data keep their original spelling so that saved hashes and computation inputs remain traceable. The paper uses **reputation weighting**, **call allowances**, **payoff**, **all-rank hard budget**, and **buyer-cap hard budget**.

The saved results include all prescribed replications, including negative relative gains and policies whose risk confidence bounds do not confirm the required standard. A confidence upper bound above 5% is distinct from a demonstration that the true probability exceeds 5%.

## Computation from market samples

The original sampling, search, and evaluation implementations are included. Full fresh execution is separate from the quick saved-record commands above and has not been validated end to end in this preparation distribution. Some legacy drivers require protocol/activation files absent from the recovered archives, as noted in `COMMANDS.md`. Use a separate output directory or working copy for computation.

## Publication status

Repository: https://github.com/alice9766/raap-supplementary. Repository release metadata, author information, the reuse license, and the archived version identifier will be completed before the formal research-materials release. No DOI has yet been assigned to these materials.
