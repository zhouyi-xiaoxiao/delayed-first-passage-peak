# Reproduction package for "Geometry-controlled disappearance of a delayed first-passage peak under localized absorption"

**Author:** Xiaoxiao Zhouyi, School of Engineering Mathematics and Technology, University of Bristol
(xiaoxiao.zhouyi@bristol.ac.uk)

**Status:** single-author article, submitted to *Physical Review E* (Jul 2026); not yet published.

**At a glance.** The article asks why the time a random walker takes to first reach a target can
follow a distribution with two peaks, and when the second peak disappears. A particle released at a
leaky trap (the sink of the model below) is often captured almost at once; a particle that escapes
wanders and is absorbed later, at the walls or on a return to the trap, so the distribution of the
absorption time can show a capture spike followed by a second, delayed peak. The article determines
the trap strength at which the delayed peak disappears and how this threshold depends on where the
trap sits. The results are cross-checked by exact lattice
calculations, Monte Carlo and Brownian-dynamics simulations and interval-arithmetic certificates;
selected algebraic identities and certificate bounds are also checked in Lean 4.
`python reproduce_all.py` regenerates the six figures and makes 96 comparisons with the values
quoted in the article and with the stored data; on the reference platform all 96 pass. A
plain-language account of this research line is at
[zhouyixiaoxiao.com/research](https://zhouyixiaoxiao.com/research/).

This archive contains the code, the stored numerical data and the reference figures that
reproduce all six figures and the numerical values quoted in the article (main text, Table II and
the appendices). The article itself is not part of this archive.

**The model.** A Brownian particle (diffusion coefficient 1/2) moves on the interval [0, 1] with
absorbing ends and a partially absorbing point sink of strength `b` at position `θ`; it is released
at `ξ`. The density `Φ(τ)` of the absorption time is an exact signed sum of exponentials. For
release at the sink, the density shows a capture spike, a valley and a delayed peak; the valley
and the delayed peak merge (a fold) at a threshold `b_c(θ)`, which is lowest (`b_c ≃ 2.165`) for a
sink at `θ ≃ 0.381` and grows as `B*/d` as the sink approaches an end, where `d = min(θ, 1 − θ)`
is the distance from the sink to the nearer end (`B* = 0.78903`; the valley and the peak merge at
time `c_* d²`, `c_* = 0.15792`; both constants come from an exactly solvable half-line problem).
For release near, but not at, the sink, the density has two interior peaks in a region of the
(release point, sink strength) plane bounded by two fold lines that meet at a cusp. The discrete
realization is a lazy random walk on a ring of `N` sites (it moves to a neighbour with probability
`q = 2/3` per step) with an absorbing target at site 0 and a one-way shortcut from site `u` to the
target, taken with probability `λ` per step; the walker starts at site `r`. With `θ = u/N`,
`ξ = r/N`, `τ = qt/N²` and `b = λN/q`, its rescaled density approaches `Φ(τ)`, with an error that
falls as `N⁻²`. The archive reproduces the threshold curve and its near-end law, the normal-form
prefactors, the two-peak region and its cusps (including the interval-arithmetic certificates of
the half-line cusps), the exact lattice calculations and their continuum limit, the lattice Monte
Carlo and Brownian-dynamics checks, the finite-gate calculation, and the numbers of the proposed
measurement.

## Quick start

Choose one of the two installations. Both create `.venv` in the archive root.

**A. Exact versions, Python 3.11 or 3.12.** The versions that produced the stored outputs
(`requirements.txt`; the pinned NumPy 2.0.2 has no wheels for Python 3.13 or newer):

```bash
git clone https://github.com/zhouyi-xiaoxiao/delayed-first-passage-peak.git
cd delayed-first-passage-peak
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_all.py                  # all computations, six figures, PASS/FAIL table
```

**B. Newer Python (3.13, 3.14).** Current package versions, except that Matplotlib stays below 3.11
(`requirements-latest.txt`; the file gives the reason):

```bash
git clone https://github.com/zhouyi-xiaoxiao/delayed-first-passage-peak.git
cd delayed-first-passage-peak
python3.14 -m venv .venv && source .venv/bin/activate     # or python3.13
python -m pip install -r requirements-latest.txt
python reproduce_all.py --numbers-only   # the same run; the exit code depends on the numbers only
```

On Windows, activate with `.venv\Scripts\activate`.

What each platform reaches (runs of December 2026):

| Platform | Installation | Numbers | Byte-for-byte comparisons |
|---|---|---|---|
| macOS, Apple silicon, Python 3.12 | A | all pass | all 12 pass |
| macOS, Apple silicon, Python 3.13 | B | all pass | the 6 data files pass, the 6 figures are listed as DIFFERS |
| macOS, Apple silicon, Python 3.14 | B | all pass | the 6 data files pass, the 6 figures are listed as DIFFERS |
| macOS, x86_64 (Rosetta 2), Python 3.14 | B | two tolerances exceeded, see below | 4 data files and the 6 figures are listed as DIFFERS |

On platforms other than the first use `--numbers-only`. In the x86_64 run two comparisons with the stored
results exceeded their tolerance by round-off, which makes the exit code 1: the determinants in
`dpma_cusp_endpoint_loci.csv`, which are finite differences, agree to 7.3×10⁻⁹ (tolerance 10⁻⁹), and the
end-arrival density of Fig. 5(b) at its smallest compared values, about 10⁻⁸ of its maximum, agrees to
1.1×10⁻⁵ (tolerance 10⁻⁶). The second one stops the step `dpma_channel_mc` and leaves its four
comparisons without input; with the stop removed for a test they pass, so no value quoted in the article
is affected. The x86_64 row combines a complete run with a rerun of seven steps after a correction and
with the Matplotlib of installation B. In the Python 3.13 run the steps were divided into four
parts that ran at the same time. Linux is not in the table; `.github/workflows/ci.yml` runs both
installations there.

`python reproduce_all.py --full` also reruns the simulations with the recorded seeds.

`reproduce_all.py` runs every script listed below, writes all results below `outputs/`
(`outputs/figures/`, `outputs/tables/`, `outputs/data/`, one log per step in `outputs/logs/`), and
ends with a table that compares each computed value with the value quoted in the article
(`outputs/summary.txt`). It also checks that the regenerated data files are identical to the
stored ones in `data/` and that the regenerated figure PDFs are identical to the reference PDFs in
`figures/`. The exit code is 0 only if every step and every comparison passes.
With `--numbers-only`, a file that is not byte-identical is listed as DIFFERS and does not count as a
failure on two conditions. Every number in a data file agrees with the stored one within the accuracy
of the solver (relative 1e-8; on the fold lines at `b` < 5×10⁻⁴, 5e-6 for `b` and 2e-7 for `τ`) or to
one unit in the last printed place. A figure is a complete PDF file with the stored page size; its
drawing is not compared. Solver residuals and the two cutoff differences `delta_b` and `delta_tau` are
near round-off and only have to stay as small as the solver allows; counts have to be equal. The
tolerances of all other comparisons are the same in both modes, and the comparisons added by `--full`
stay strict.
`python reproduce_all.py --list` lists the steps; `--only STEP ...` runs a subset, and comparisons
whose inputs come from steps that have not been run are then reported as NOT RUN rather than as
failures (`--checks-only` repeats the comparisons on existing outputs). Every script can also be
run on its own, from any directory, e.g. `python code/fig2_threshold.py`.

**Runtime.** The default mode takes about 5 minutes on one core of a recent laptop (the longest
steps are the scan beyond the cusp, about 1.5 minutes, and the half-line checks, about 30 s).
`--full` adds about 4 minutes: the lattice Monte Carlo (4×10⁵ walkers, about 10 s), the Brownian
dynamics of Fig. 6 (about 15 s) and of Fig. 3(c) (about one minute), and the gate-width/time-step
sweep (fifteen Brownian-dynamics runs of 6×10⁴ trajectories, about two minutes). All simulations
use the recorded seeds and, with the package versions below, reproduce the stored histograms,
route counts and samples bit for bit; `--full` checks this and redraws Figs. 5 and 6 from the
regenerated data. If `python-flint` is installed, `--full` also reruns the two Arb certificates and
checks that they reproduce the stored enclosures; otherwise the stored certificates in `data/` are used (their decimal bounds are checked in exact
rational arithmetic in every run, see below). If `lean` is installed, `--full` also checks the two
modules of `formal/` that need no mathlib.

## Requirements

Python 3.11 or 3.12 with `requirements.txt`, or a newer Python with `requirements-latest.txt`. The
stored outputs were produced with Python 3.12.13, NumPy 2.0.2, SciPy
1.17.1, mpmath 1.4.1, Matplotlib 3.9.4 and pytest 9.0.3, with the dependencies of these packages
pinned in `requirements.txt`, on macOS on Apple silicon (arm64; NumPy with the Accelerate BLAS).
Every numerical comparison has a tolerance. The few that bound or resolve round-off itself can exceed it
on another platform (see Quick start). The comparisons that
require identical bytes (regenerated data files and figure PDFs, rerun simulations) are expected to
hold on this reference platform with the pinned versions; elsewhere, last-digit differences of the
system math library or of the font subsetting can make them report "differs" while all numerical
comparisons pass (`--numbers-only` is meant for this case). Optional: `python-flint==0.9.0` (Arb certificates), `pdffonts` from poppler (font
check of the figure PDFs), and Lean 4 (`formal/`; see `formal/README.md`).

## Contents

| Path | Contents |
|---|---|
| `reproduce_all.py` | driver: runs all steps and compares the results with the article |
| `requirements.txt`, `requirements-latest.txt` | exact package versions of the stored outputs; lower limits for newer Python |
| `code/` | all scripts (see the map below); `paths.py` defines the input/output locations, `test_numbers_only.py` tests `--numbers-only` |
| `data/` | stored inputs of the plot-only figure scripts and stored results of the simulations and certificates (see below) |
| `data/reference_logs/` | logs of the full simulation runs (lattice Monte Carlo, Brownian dynamics, gate-width/time-step sweep) |
| `figures/` | the six figure PDFs of the article, as reference outputs |
| `formal/` | Lean 4 sources of the formally checked algebraic identities and of the exact checks of the certificate bounds |
| `.github/workflows/ci.yml` | automatic run of `reproduce_all.py --numbers-only` on Linux |
| `MANIFEST.csv`, `SHA256SUMS` | file list with sizes, roles and SHA-256 checksums |

## Map: article → script → data

Figures (all written to `outputs/figures/`, PDF and 150-dpi PNG):

| Figure | Script | Stored input |
|---|---|---|
| Fig. 1 model and density shapes | `code/fig1_model_morphology.py` | none (computed; checked against Talbot inversion) |
| Fig. 2 threshold `b_c(θ)`, densities, approach to the threshold | `code/fig2_threshold.py` | `data/dpma_boundary_generated.csv` (from `dpma_saddle_node_bc_theta.py`), `data/dpma_fold_scaling_generated.csv` (from `dpma_saddle_node_certification.py`) |
| Fig. 3 near-end (half-line) limit | `code/fig3_near_end.py` | `data/dpma_boundary_generated.csv`, `data/dpma_endpoint_law.txt` (from `dpma_endpoint_law.py`), `data/dpma_endpoint_bd.npz` (Brownian dynamics, rerun with `--rerun-bd`) |
| Fig. 4 two-peak region | `code/fig4_two_peak_region.py` | `data/dpma_offgate_dense.csv` (from `dpma_offgate_dense.py`), `data/dpma_offgate_phase.csv/.json` (from `dpma_offgate_phase.py`) |
| Fig. 5 lattice checks | `code/fig5_lattice_checks.py` | `data/dpma_channel_mc_data.npz/.json` (from `dpma_channel_mc.py --simulate`) |
| Fig. 6 Brownian dynamics, finite gate | `code/fig6_brownian_dynamics.py` | `data/dpma_brownian_fold_data.npz/.json` (from `dpma_brownian_fold.py --simulate`) |

<details>
<summary>Every quoted number → script (32 rows)</summary>

Quoted numbers (logs and tables in `outputs/tables/`):

| Article | Quantity | Script |
|---|---|---|
| Sec. II C, App. B | lattice vs continuum density at `N = 1200` (≲ 8×10⁻⁵, exponent 2.00), residues per mode | `lattice_continuum_convergence.py` |
| Sec. II C, App. A, App. D | lattice poles as roots of `D_u`; closed-form residues `W_j = q N_{r,u}(y_j)/D_u'(y_j)` against the eigenvector residues; certain absorption and mean from the closed forms; the `N = 1200` comparison repeated with the closed-form residues | `lattice_closed_form_residues.py` |
| Sec. III A, App. C | at most one interior maximum for release at the sink | `supplementary_checks.py` (part E), `dpma_window_scan.py` |
| Sec. III A, V | capture share near the delayed peak (about one half at `b = 2.6`; continuum 0.523, lattice 0.521) | `supplementary_checks.py` (part A), `dpma_channel_mc.py` |
| Sec. III B, App. C | no fold with two exponentials; three-term ratio | `finite_mode_algebra.py`, `formal/` |
| Sec. III C | `b_c(1/2) = 3.0764`, `τ_c = 0.03836`, minimum 2.165 at `θ ≃ 0.381` | `dpma_saddle_node_bc_theta.py` |
| Sec. III C | curvature `b_c(1/2+ε) ≃ 3.076 − 133 ε²` | `dpma_normal_form.py` (part v) |
| Sec. III C, App. D | single interval in `b` (dense scans, seven `θ`) | `dpma_window_scan.py` |
| Sec. III C, App. D | lattice threshold `b_{c,N} − b_c ≃ 47/N²`, slope −2.001; `N²(b_{c,N} − b_c)` = 47.247 at `N = 1200`, extrapolated limit 47.25 | `dpma_bcN_convergence.py` |
| Sec. III C, Table II, App. D | nondegeneracy margins: minima 1.82996 and 0.49574; cutoff sensitivity ≤ 4×10⁻⁶ | `dpma_fold_branch_margins.py` |
| Sec. III D, App. C | `B* = 0.78903`, `c_* = 0.15792`; margins −2.69248, −0.50033; Jacobian −1.69×10³ | `dpma_halfline_bstar.py` |
| Sec. III D, App. C | `b_c θ = 0.789026` for `θ ∈ [0.20, 0.27]` (bisection) | `dpma_endpoint_law.py` |
| Sec. III D, App. D | `\|b_c d − B*\| ≤ 2×10⁻⁵` for `d ≤ 0.30`; direct folds for `d = 0.05–0.175`; half-line Brownian dynamics χ²/dof | `fig3_near_end.py` |
| Sec. III D, App. D | hatched region of Fig. 2(a): pair at `0.98 B*/θ`, none at `1.02 B*/θ` (`θ = 0.10, 0.15`) | `small_theta_check.py` |
| Sec. III D | odds `2B`; crude estimate `18e⁻³ ≈ 0.90` at `σ = 1/6`; 78% still diffusing, 1% at the wall at the merger | `endpoint_physics_checks.py`, `supplementary_checks.py` (part B) |
| Sec. III D, F, App. C | mean `≈ 0.39 d` at threshold; `dμ₁/db ≃ 1.10`; lattice mean and `π_sc` vs closed forms | `dpma_mfpt_smoothness.py` |
| Sec. III E, App. C | `A_τ = 0.0247518`, `A_Φ = 0.357444`; agreement < 2×10⁻⁴; fitted slopes 0.5010, 1.5020 | `dpma_normal_form.py`, `dpma_saddle_node_certification.py` |
| Sec. V, App. C | K-mode truncation: 3.046, 3.0766, 3.0764 | `mode_truncation_check.py` |
| Sec. IV, App. C | range 1.839 < b < 3.862 at `ξ = 0.40`; cusp (0.3788, 5.816, 0.01608) and its nondegeneracy; `b_+(0.44) = 3.13660`; lower-line asymptote ratios | `dpma_offgate_phase.py`, `dpma_offgate_dense.py` |
| Sec. IV | `C_b = 4352.656`; direct solves at `δ = 10⁻³` | `dpma_start_asymptotics.py` |
| Sec. IV, App. D | no two-peak density beyond the cusp (39 × 400 grid) | `scan_beyond_cusp.py` |
| Sec. IV | half-line cusps; interval cusp loci (`k ≤ 120, 160, 220`) | `cusp_endpoint_continuation.py` |
| App. C | half-line transform for arbitrary release `X`: `f̂(0) = 1`, the limits `B = 0` and `X = 1`, branch-cut density against Talbot inversion | `halfline_transform_checks.py` |
| App. C, App. D | exact rational checks of every interval-Newton inclusion and sign exclusion of the boxes `Q₋`, `Q₊`, the Krawczyk certificate, the factorization of the cusp Jacobian, and an independent double-precision cusp solve inside the boxes; the same comparisons as Lean statements | `certificate_rational_checks.py` → `formal/FormalLean/CuspCertificateDecimals.lean` |
| App. C, App. D, Table II | Arb certificates of the two half-line cusp boxes | `halfline_cusp_interval_newton.py`, `halfline_cusp_krawczyk.py` (need `python-flint`); stored results `data/dpma_interval_certificates.json`, `data/dpma_halfline_cusp_interval_certificate.json` |
| Sec. V, Table II | MC `π_sc = 0.5647 ± 0.0008` vs 0.5652 (from the stored per-route counts); MC histogram against the exact lattice bin probabilities; `θ = 0.38` lattice densities | `dpma_channel_mc.py` |
| Sec. V, App. D | finite gate `b_+^(ℓ)` = 3.02335, 3.07553, 3.10494; extrapolation 3.13657 | `dpma_finite_gate_check.py`, `measurement_window_ratio.py` (exact gate, no mesh) |
| Sec. V, App. D | gate width and time step: late peak within two bins (largest offset 1.48 bins) | `dpma_bd_convergence.py` (`--full`; log in `data/reference_logs/`) |
| Sec. VI, App. D | window ratio: `τ_v`, `τ_p`, `R_c`, `f_p`, `f_v`, `dR/db`, `N_t = 51 086, 319 287`, other window designs | `measurement_window_ratio.py` |
| Sec. VI, App. D | `R = 1` at `b = 2.821`; trials for `R > 1`, probability 0.64 of finding `R > 1` at the one-sided 5% level, factor 2.7 for probability 0.95; mean-based calibration; `κ`; gate of the example, `ℓ/L = 0.05` (exact gate, no mesh): `b_+^(ℓ)` = 3.0005, `R = 1` at `b = 2.714`, at `b = 2` `R = 1.098`, 1.6×10⁴ trials and mean 0.1346; colloid example with this finite-gate model (`κ ≃ 2.1 s⁻¹`, about 17 h) | `measurement_shape_test.py` |
| Table II, rows 1–3 | jump condition, closed forms of `I` and `J`, normalization identity | `dpma_verification_table.py`, `test_dpma_identities.py` |
| App. A–C, App. D (formal verification) | exact algebraic identities, the cusp Jacobian factorization, and the decimal bounds of the cusp certificates | `formal/` (Lean 4; modules 8 and 9 need no mathlib and are checked by `--full` when `lean` is installed) |

</details>

## Stored data

`data/` holds (i) the inputs of the plot-only figure scripts, which the corresponding scripts
regenerate (`reproduce_all.py` checks that the regenerated files are identical), (ii) processed
results of the simulations (histogram counts and densities, exact curves, parameters and seeds; no
raw trajectories, except the 2×10⁵ absorption times per value of `B` of the half-line Brownian
dynamics in `dpma_endpoint_bd.npz`), and (iii) the outputs of the Arb certificates
(`dpma_interval_certificates.json`, `dpma_halfline_cusp_interval_certificate.json`) and of the cusp
continuation (`cusp_endpoint_continuation.json`, `dpma_cusp_endpoint_loci.csv`).
`dpma_channel_mc_data.npz` also holds the per-route counts of the Monte Carlo run (absorption through
the shortcut or at an end), from which `π_sc` and its standard error are recomputed;
`dpma_channel_mc_summary.json` summarizes them. `data/reference_logs/` holds the logs of the
`--full` simulation runs.

## License

The code (`code/`, `reproduce_all.py`, the Lean sources in `formal/`) and the build configuration
(`requirements.txt`, `requirements-latest.txt`, `.github/`, `.gitignore`, `formal/lakefile.toml`, `formal/lean-toolchain`,
`formal/lake-manifest.json`) are released under the MIT License (`LICENSE`). The data (`data/`),
the figures (`figures/`) and the documentation (`README.md`, `llms.txt`, `formal/README.md`,
`formal/axioms_report.txt`, `CITATION.cff`, `MANIFEST.csv`, `SHA256SUMS`) are released under the
Creative Commons Attribution 4.0 International License (`LICENSE-CC-BY-4.0`).

## How to cite

Please cite the article and this archive: Xiaoxiao Zhouyi, *Reproduction package for
"Geometry-controlled disappearance of a delayed first-passage peak under localized absorption"*,
version v1.0.1, https://github.com/zhouyi-xiaoxiao/delayed-first-passage-peak (see
`CITATION.cff`). The main branch carries documentation and licence-file updates made after that release. Verify the files from the archive root with `shasum -a 256 -c SHA256SUMS` (macOS)
or `sha256sum -c SHA256SUMS` (Linux).

## Common questions

### What does this repository provide?
It provides the research materials described above, including the documented source, records, and reproduction or verification entry points that are present in this repository.

### How do I reproduce the results?
Start with the repository-specific commands in the README. Run the listed environment setup first, then the named reproduction, test, or report-generation command.

### Which claims are supported?
Only results recorded in the README, papers, data records, tests, and certificates in this repository are in scope.

## Related projects and author

- Research portfolio: https://zhouyixiaoxiao.com/research/
- Author: https://zhouyixiaoxiao.com/
- GitHub: https://github.com/zhouyi-xiaoxiao

### BibTeX

```bibtex
@software{zhouyi_delayed_first_passage_peak,
  author = {Zhouyi, Xiaoxiao},
  title = {Geometry-controlled disappearance of a delayed first-passage peak under localized absorption},
  year = {2026},
  url = {https://github.com/zhouyi-xiaoxiao/delayed-first-passage-peak}
}
```

