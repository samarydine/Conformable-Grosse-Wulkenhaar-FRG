# Numerics for "Renormalisation group flow of conformable Grosse–Wulkenhaar models"

D. Ousmane Samary, B. W. Kpera, A. Akpassou (2026).

Python code that recomputes the tables, the figures and the numbers quoted in the paper. Every printed number is compared with
the computed value, with a tolerance of about half a unit of its last digit. The few looser tolerances are written in the
scripts. A script ends with an error if one comparison fails.

```
cd conformable-gw-numerics
pip install -r requirements.txt
python run_all.py          # everything, about 30 min
python run_all.py quick    # without the long scripts
python run_all.py test     # fast tests only
```

| Script | Content | In the paper |
|---|---|---|
| `identities.py` | closed-form identities, with sympy | all sections |
| `s02_weyl_law.py` | levels, Weyl law, tadpole constants | §2.1, Remark 2.2, Table 2 |
| `s04_planar_equation.py` | planar equation (4.2), ratio Υ, Ward relation (4.3); option `quick` skips h = 0.025 | §4, App. E |
| `s05_table3_table11.py` | coefficient c at order ω², D = 2 and 4 | Tables 3 and 11, Prop. 5.6 |
| `s05_finite_omega.py` | c at finite ω (about 10 min) | Table 3, second column |
| `s05_table4_double_commutator.py` | double commutator, α near 1/N | Table 4, App. B, Remark 5.5 |
| `s06_s07_flows.py` | flows below and on the critical line, spectrum of Δ⋆ | Table 5, §6, §7, Remark 7.9 |
| `s08_frg.py` | Wetterich flow, planar LPA, regulators, exact spectrum | Tables 6 and 7, §8 |
| `s08_table8_t3.py` | T3 flow and its fold | Table 8, Remark 8.14 |
| `appD_checks.py` | power counting on 110 302 contractions, tadpole, jump sums | App. D, Tables 9 and 10 |
| `figures.py` | the three figures, written to `figures/` | Figures 1–3 |

All the code is in the folder `conformable-gw-numerics/`: the scripts in `scripts/`, the functions in `cgw/`, the outputs of the last
run in `results/` (text and JSON).

## Method
The planar oscillator is diagonalised in two independent ways: on a periodic grid with the discrete Fourier transform
(`cgw.spectrum.planar`), and in a truncated harmonic-oscillator basis (`planar_ho`). The two are compared in the scripts.
The sums over levels are completed by the Weyl law above the last level.

## Limits
- Agreement with the printed digits is a check of the numbers, not a proof of the statements.
- The fold of the T3 flow and the spectral gap of Δ⋆ are numerical observations.

## Licence
MIT, see the file `LICENSE` at the root of the repository.
