# The model, the checks and what is left out

The short version is in [README.md](README.md), the full one in [report/report.pdf](report/report.pdf).

## The model

| Part | Baseline model | Extended model |
|---|---|---|
| wall temperature | 15 Gaussian functions of width 0.15, prior standard deviation 0.5 | the same |
| noise level | 0.02, taken as known | unknown: a grid of 80 values, weighted by the measurements |
| errors of two sensors | independent | correlated over an unknown length: a grid of 7 values |
| posterior | one normal distribution | a sum of normal distributions, one for each pair of grid values |

![From one fixed noise level to many](figures/0_lists.png)

On the real plate the measurements give a noise level of 0.022 (90 % between 0.020 and 0.026) and no correlation of the
errors. The band becomes 11 % wider than in the baseline model, and all ten true values stay inside.

## Checks

| Check | Result |
|---|---|
| the baseline model, against the code of the [first project](https://github.com/RezaKhosravi72/Bayesian-Inference-for-an-Inverse-Heat-Conduction-Problem) | the same wall, to 10 digits |
| the code here against a first, longer code with other formulas (not in this repository) | the 35 coverages agree within 0.1 percentage points |
| every sensor left out once | 93 of 100 measurements inside their 90 % band |
| ten true wall temperatures | 10 of 10 inside the 90 % band |
| Gibbs sampling and NUTS against the sum over the grid (noise level unknown) | the wall differs by less than 0.05 standard deviations |
| a published example (Alghamdi et al. 2024, Section 2) | our solver gives their matrix to 14 digits; one formula gives the intervals of their sampler (run again here), closely in two of four cases (the report states the difference in the other two) |

## What is left out

**Numbers that the scripts here do not make.** Some numbers of the report come from a first, longer
code, which ran on a compute cluster and is not in this repository: the real plate
with an unknown width or amplitude, the left-out sensors for the eight widths, and everything under "Alternatives for the wall", with the rougher sine waves.

**The published example.** The last check and figure 7 of the report compare a run of the code of Alghamdi et al. with one
formula. That code carries no licence. So the numbers of its run, and the script that reads them, are left out of this
repository; the report shows the result as a picture. `plots.py` draws all other figures.

## Sources

- J. Wang and N. Zabaras, *Hierarchical Bayesian models for inverse problems in heat conduction*, Inverse Problems 21 (2005) 183.
- J. P. Kaipio and C. Fox, *The Bayesian framework for inverse problems in heat transfer*, Heat Transfer Engineering 32 (2011) 718.
- A. M. A. Alghamdi et al., *CUQIpy: II. Computational uncertainty quantification for PDE-based inverse problems in Python*, Inverse Problems 40 (2024) 045010.
- A. Wirgin, *The inverse crime*, arXiv:math-ph/0401050 (2004).
