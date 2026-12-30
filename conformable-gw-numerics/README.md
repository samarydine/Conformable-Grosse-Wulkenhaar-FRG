# conformable-gw-numerics

Programs for "Renormalisation group flow of conformable Grosse–Wulkenhaar models". The list of the results and of the scripts is in
the `README.md` at the root of the repository.

```
pip install -r requirements.txt
python run_all.py test
```

| Module of `cgw/` | Content |
|---|---|
| `spectrum.py` | levels and coordinates of the planar oscillator, Weyl constants |
| `coefficient.py`, `finite_omega.py` | coefficient c at order ω² and at finite ω |
| `planar_equation.py`, `gw4.py` | planar equation and planar four-point relation |
| `flows.py` | one-loop flows below and on the critical line |
| `frg.py`, `regulator.py`, `t3.py` | truncations of the Wetterich equation |
| `report.py` | comparison of the computed numbers with those of the article |
