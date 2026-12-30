# Supplementary material: Renormalisation group flow of conformable Grosse–Wulkenhaar models

D. Ousmane Samary, B. W. Kpera, A. Akpassou (2026)

This repository contains the Python programs of the article. They recompute its tables, its figures and the numbers quoted in
the text, and they check its closed formulas symbolically. No proof of the article depends on them.

## What is in the repository

| Folder or file | Content |
|---|---|
| `conformable-gw-numerics/scripts/` | one script per section of the article |
| `conformable-gw-numerics/cgw/` | the functions used by the scripts |
| `conformable-gw-numerics/results/` | the outputs of the last run, as text and as JSON |
| `conformable-gw-numerics/figures/` | Figures 2–4 of the article, as PDF |
| `conformable-gw-numerics/run_all.py` | runs all the scripts |
| `CITATION.cff` | how to cite the programs |

## How to run the programs

Python 3.10 or later is needed.

```
cd conformable-gw-numerics
pip install -r requirements.txt
python run_all.py test     # fast tests, a few minutes
python run_all.py quick    # without the long scripts
python run_all.py          # everything, about 30 minutes
```

Each script can also be run alone, for example `python scripts/s02_weyl_law.py`. For every number the script prints the computed
value and the value of the article, and `OK` or `FAILED`. The tolerance is half a unit of the last printed digit. The few larger
tolerances are written in the scripts. A script ends with an error if one comparison fails.

## Where to find each result

| Article | Statement or number | Script |
|---|---|---|
| Section 2, Table 2, Remark 3.4 | levels, Weyl law, tadpole constants | `s02_weyl_law.py` |
| Section 4, Appendix A | planar equation (4.2), ratio Υ, Ward relation (4.3) | `s04_planar_equation.py` |
| Section 5, Table 3 | power counting on 110 302 contractions, planar tadpole | `s05_renormalisability.py` |
| Section 6, Tables 5 and 12, Prop. 6.8 | coefficient c at order ω², D = 2 and 4 | `s06_coefficient_c.py` |
| Table 5, second column | coefficient c at finite ω (about 10 minutes) | `s06_finite_omega.py` |
| Table 4, Lemma 6.6, Remark 6.7 | double commutator, α near 1/N | `s06_double_commutator.py` |
| Lemma 6.4, (6.9), Appendix A | limit r(T) → 1, heat trace, bound on c₁₂ | `s06_semiclassical_limit.py` |
| Sections 7 and 8, Table 6, Remark 8.8 | flows below and on the critical line, spectrum of Δ⋆ | `s07_s08_flows.py` |
| Section 9, Table 7, Appendix A | one line as an average, bounds (9.5)–(9.7) and (9.9), imaginary part of the traces, brackets in phase space | `s09_beyond_self_dual.py` |
| Section 9.9, Table 8 | sums over the jumps | `s05_renormalisability.py` |
| Section 10, Tables 9 and 10 | Wetterich flow, planar LPA, regulators, exact spectrum | `s10_frg.py` |
| Table 11, Remark 10.14 | T3 flow and its fold | `s10_t3.py` |
| all sections | closed-form identities, with sympy | `identities.py` |
| Figures 2–4 | the three figures | `figures.py` |

## Method

The planar oscillator is diagonalised in two independent ways: on a periodic grid with the discrete Fourier transform
(`cgw.spectrum.planar`), and in a truncated basis of harmonic-oscillator states (`cgw.spectrum.planar_ho`). The scripts compare
the two. The sums over the levels are completed by the Weyl law above the last level. The Monte Carlo averages of Section 9 use a
fixed seed.

## What these programs do not show

- Agreement with the printed digits is a check of the numbers, not a proof of the statements.
- The renormalisability theorems of Sections 5 and 9 are proved in the article. The programs test some of the estimates, on small
  matrices, and not the theorems.
- The fold of the T3 flow, the spectral gap of Δ⋆ and the exponent suggested by Table 7 are numerical observations.

## Citation and licence

Please cite the article and the archived version of the programs, doi:10.5281/zenodo.25565787. The licence is MIT (file `LICENSE`).
