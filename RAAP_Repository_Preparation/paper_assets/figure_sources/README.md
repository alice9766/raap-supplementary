# Figure-source dependency disclosure

The accepted supplementary figures FigS1.pdf, FigS2.pdf, and FigS3.pdf are self-contained vector assets with embedded fonts and can be compiled in Overleaf without any plotting helper. Their three CSV inputs exactly match the archived reproduction inputs under `paper_assets/figure_inputs/`. See `COMMANDS.md` in the computational package for executable preview commands.

The original plotting scripts supplied by Claude are retained for provenance. Their typography depends on an external `claude-science/skills/sci-core-figure-style/kernel.py` that was not included in the handoff. The supplied PDF metadata records Matplotlib 3.11.2. The scripts read `RAAP_FIG_DATA` (a folder ending with a path separator) and `RAAP_FIG_OUT` (an existing output folder); absent these variables, their defaults refer to the original drawing environment.

Without that helper, the original scripts fall back to default Matplotlib style. Their fallback `render_check` returns empty lists without performing inspection, so this output must not be interpreted as a successful visual validation. Exact re-export of the approved typography has not been established from the standalone scripts.

A bounded local attempt replacing the private helper with explicit STIXGeneral sizes, boxed axes, left-aligned titles and embedded TrueType fonts could generate all three figures using Matplotlib 3.10.8, but did not reproduce all text positions. The approved PDF assets were therefore retained byte-for-byte; the unvalidated candidate remains outside the deliverable project. No plotting or data change is needed for document compilation.
