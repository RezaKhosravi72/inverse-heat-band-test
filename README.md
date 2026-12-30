# Is the band still right when an assumption is wrong?

One wall of a square plate has an unknown temperature. The [first version](https://github.com/RezaKhosravi72/Bayesian-Inference-for-an-Inverse-Heat-Conduction-Problem)
of this project inferred it from 100 noisy temperatures measured inside the plate, and gave a 90 % band around the answer.

![The plate, the unknown wall temperature and the 100 sensors](figures/0_setup.png)

That band is right only if the assumptions of the model hold. This version makes each assumption wrong on purpose, counts
how often the true wall is still inside the band, and keeps the changes of the model that repair it.

![Five ways in which the model can be wrong](figures/0_cases.png)

## The answer

![How often the true wall is inside the 90 % band](figures/3_tests.png)

Each row is 2000 made-up plates. A 90 % band should hold the true wall in 90 % of the cases.

1. **Wrong about the errors: the readings can repair it.** The noise level and the length over which the errors of
   neighbouring sensors are related become unknowns. The readings determine both. With twice the noise the band holds the
   true wall in 91 % of the cases, where the first version reached 63 %.
2. **Wrong about the wall: the readings cannot repair it.** Letting the readings choose the width of the bumps passes the
   test on made-up walls of the same kind. It fails on walls of another kind, and on the real plate: there the readings
   prefer wide bumps, the band becomes narrow, and four of the ten true values fall outside.
3. **The reason is the same as in the first version.** The 100 sensors determine about six of the fifteen combinations of
   the coefficients. What decides the others must come from outside the readings.

![The readings prefer wide bumps. The true values do not.](figures/5_wall_width.png)

## The model

| Part | First version | This version |
|---|---|---|
| wall temperature | 15 bumps of width 0.15, prior standard deviation 0.5 | the same |
| noise level | 0.02, taken as known | unknown: a list of 80 values, weighted by the readings |
| errors of two sensors | independent | related over an unknown length: a list of 7 values |
| posterior | one normal distribution | a sum of normal distributions, one for each pair of list values |

![A fixed number becomes a list](figures/0_lists.png)

On the real plate the readings give a noise level of 0.022 (90 % between 0.020 and 0.026) and no relation between the
errors. The band becomes 11 % wider than in the first version, and all ten true values stay inside.

## Checks

| Check | Result |
|---|---|
| the first version, run again | the same wall, to 10 digits |
| the code here against a first, longer code with other formulas (not in this repository) | the 35 shares agree within 0.1 percentage points |
| every sensor held back once | 93 of 100 readings inside their 90 % band |
| ten true wall temperatures | 10 of 10 inside the 90 % band |
| Gibbs sampling and NUTS against the sum over the list (noise level unknown) | the wall differs by less than 0.05 standard deviations |
| a published example (Alghamdi et al. 2024, Section 2) | our solver gives their matrix to 14 digits; one formula gives the intervals of their sampler (run again here), closely in two of four cases (the report states the difference in the other two) |

## Run it

```bash
pip install -r requirements.txt
python heat.py       # the real plate, a few seconds
python tests.py      # the made-up plates, some minutes
python compare.py    # optional: Gibbs sampling and NUTS, two minutes
python plots.py      # the figures
```

The code was run with Python 3.12 on Linux; `heat.py` and `plots.py` also on macOS.

## Files

| File | Content |
|---|---|
| `heat.py` | the real plate: the model, the fit, two tests, and the width that the readings cannot determine |
| `tests.py` | 2000 made-up plates for each of seven cases, with five models |
| `compare.py` | the same posterior with Gibbs sampling and with NUTS in PyMC |
| `plots.py` | figures 1 to 7, from the saved results |
| `data/measurements.npz` | positions and values of the readings, noise level, ten true wall temperatures |
| `results/` | the saved results |
| `figures/`, `animations/` | the figures and two short films, with their sources. The three schematics come from `figures/tikz/` |
| `report/report.pdf` | the report: the tests, the real plate, the checks, what was left out |
| `PLAN.md` | the plan, written before the first run. Not changed afterwards, except that one line on private study notes is left out |

The data come from a coding challenge on Bayesian inference.

**Words of the plan.** In `PLAN.md`, "the short version" is the code in this repository. "The long runs" are a first, longer
code, which ran on a compute cluster and is not in this repository. "Appendix, review 3" and `test_assumptions.py` belong to
the first version.

**Numbers that the scripts here do not make.** Some numbers of the report come from that first, longer code: the real plate
with an unknown width or size, the held-back sensors for the eight widths, and everything under "tried and not kept".

**The published example.** The last check and figure 8 of the report compare a run of the code of Alghamdi et al. with one
formula. That code carries no licence. So the numbers of its run, and the script that reads them, are left out of this
repository; figure 8 shows the result as a picture. `plots.py` draws figures 1 to 7.

## Films

200 plates with twice the noise, counted one by one ([mp4](animations/counting.mp4)):

![Counting the plates](animations/counting.gif)

The real plate, fitted with bumps of every width ([mp4](animations/width.mp4)):

![One width after the other](animations/width.gif)

## Sources

- J. Wang and N. Zabaras, *Hierarchical Bayesian models for inverse problems in heat conduction*, Inverse Problems 21 (2005) 183.
- J. P. Kaipio and C. Fox, *The Bayesian framework for inverse problems in heat transfer*, Heat Transfer Engineering 32 (2011) 718.
- A. M. A. Alghamdi et al., *CUQIpy: II. Computational uncertainty quantification for PDE-based inverse problems in Python*, Inverse Problems 40 (2024) 045010.
- A. Wirgin, *The inverse crime*, arXiv:math-ph/0401050 (2004).

Author: Reza Khosravi. Tools: see [`TOOLS.md`](TOOLS.md).
