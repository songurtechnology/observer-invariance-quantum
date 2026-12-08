# Which observers see particles? Code and data

Code, raw results and LaTeX source for the paper:

> Şoreş Songur, *Which Observers See Particles? The Vacuum-Inertness Criterion in Quantum Physics* (2026, preprint).

Archived on Zenodo: DOI [10.5281/zenodo.24961828](https://doi.org/10.5281/zenodo.24961828).

It continues [observer-invariance](https://github.com/songurtechnology/observer-invariance) (DOI [10.5281/zenodo.24943161](https://doi.org/10.5281/zenodo.24943161)), which introduced the vacuum-inertness criterion in Life-like cellular automata.

Everything is plain Python (NumPy, SciPy, Matplotlib) and deterministic. Every number in the paper can be regenerated from this folder. The JSON files are the outputs of the run that the paper reports.

## Quick start

```bash
pip install -r requirements.txt
bash run_all.sh          # about 15 minutes on a laptop; each script can also be run alone
```

Run every command from this folder.

## Where each result comes from

| Paper | Script | Output | Key number |
| --- | --- | --- | --- |
| 5 method check (12 accelerated rates) | `experiments.py` (E0) | `results.json` | worst relative error 3.4 × 10⁻⁴ |
| 5.1, Figure 1: trace that stays vs trace that grows | `experiments.py` (E1), `make_figure1.py` | `results.json` | slope 2.9776880788842 × 10⁻⁴ vs Unruh rate 2.9776880788838 × 10⁻⁴ |
| 5.2 Reeh-Schlieder floor | `experiments.py` (E2) | `results.json` | 2.9 × 10⁻² → 2.1 × 10⁻⁶ |
| 5.3 sixteen observers | `experiments.py` (E3) | `results.json` | exactly the inertial ones are inert |
| 5.3 independent check | `check_contour.py` | `check_contour.json` | agreement 2.6 × 10⁻⁵ or better |
| 5.2 independent check | `check_floor.py` | `check_floor.json` | agreement 3 × 10⁻⁵ or better |
| 5.4 sufficiency test | `sufficiency.py` | `sufficiency.json` | 9% to 76% agreement |
| 5.4 independent check | `check_sufficiency.py` | `check_sufficiency.json` | agreement 2.7 × 10⁻⁷ or better |
| 5.5 strongest inert touch | `strongest.py` | `strongest.json` | see paper table |
| 5.5 bank of 13 gaps | `composite.py` | `composite.json` | 93% to 94% agreement |
| 5.5 independent check | `check_composite.py` | `check_composite.json` | no difference |
| 5.6 scale invariance, single-gap divergence, edge scan | `theorem_check.py` | `theorem_check.json` | worst single-gap ratio 1.9 × 10²⁸⁶ at ε = 10⁻²⁰ |
| 5.6 covariance theorem, zero-mean packets | `theorem_check2.py` | `theorem_check2.json` | deviation from R_v = D⁻²R_0: 8.7 × 10⁻¹⁰ |
| 5.6 predicted agreement | `theorem_check3.py` | `theorem_check3.json` | 90%, largest ratio 16.000 |

`udw.py` holds the shared engine: response spectra, switching functions, and the subtraction formula for stationary rates. `paper.tex` is the LaTeX source of the paper; build it with `xelatex` after running `make_figure1.py`.

## Notes

- Units ħ = c = 1; detector gap Ω = 1 and coupling λ = 1 unless a script says otherwise.
- Licence: code under MIT (`LICENSE`); results, figure and paper source under CC BY 4.0 (`LICENSE-DATA.md`). How to cite: `CITATION.cff`.
- Development was assisted by Claude (Anthropic); see the paper's Contributions paragraph.
