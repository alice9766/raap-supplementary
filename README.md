# RAAP supplementary materials

Materials for **Reputation-adjusted allocation and pricing of API call allowances under the provider's commitment budget risk**.

## Materials

- [Computational methods and supplementary results (PDF)](RAAP_Computational_Supplement.pdf)
- [Code, configurations, computational records, and figure inputs](RAAP_Repository_Preparation/)
- [Computational package overview](RAAP_Repository_Preparation/README.md)
- [Running the code and reproducing saved-record summaries](RAAP_Repository_Preparation/COMMANDS.md)
- [Experiment-to-file map](RAAP_Repository_Preparation/EXPERIMENT_MAP.md)

The computational supplement is organized into Sections A–I, with Tables S1–S11 and Figures S1–S3. The eleven approved figure PDFs are stored under `RAAP_Repository_Preparation/paper_assets/figures/` using the current manuscript numbers. Historical code and data filenames retain their original identifiers; the experiment-to-file map links them to the current paper and supplement numbers. Citations in the PDF use the manuscript's reference numbering. The manuscript and theoretical proofs in Appendices A–C are prepared for journal submission and are not included here. LaTeX typesetting sources are not included in this repository.

## Using the computational materials

In a local copy of this repository, open the `RAAP_Repository_Preparation` folder and follow its `README.md` and `COMMANDS.md`. Run the documented commands from that folder. It also contains `EXPERIMENT_MAP.md`, which maps the experiments to the relevant code and records, and `requirements.txt`, which lists the Python dependencies.

The computational package preserves the model and computation code, experiment configurations, selected policies, replication-level results, risk evaluation records, and figure inputs. The saved-record commands reconstruct reported summaries and figure inputs without generating new market samples or searching for new policies. The approved vector PDFs are supplied unchanged; the legacy plotting entry reconstructs earlier layouts, and the three supplementary plotting scripts can produce previews without the original typography helper. See `COMMANDS.md` for details.

Full fresh execution is separate from saved-record reproduction and has not been validated end to end in this preparation distribution. Some archived drivers require protocol or activation files absent from the recovered archives; the included `COMMANDS.md` documents this distinction.

## File integrity

From the repository root, run `shasum -a 256 -c SHA256SUMS.txt` (macOS) or `sha256sum -c SHA256SUMS.txt` (Linux). The computational package also has a `FILE_MANIFEST.csv` with paths, sizes, and SHA-256 hashes. The checksum list excludes itself and macOS `.DS_Store` files.

## Release status

These are preparation materials. Author information, reuse licenses, and the archived release identifier will be completed before the formal research-materials release. No DOI has yet been assigned to these materials.
