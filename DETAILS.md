# The model, the checks and what is left out

The short version is in [README.md](README.md), the full one in [report/report.pdf](report/report.pdf).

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

## What is left out

**Words of the plan.** In `PLAN.md`, "the short version" is the code in this repository. "The long runs" are a first, longer
code, which ran on a compute cluster and is not in this repository. "Appendix, review 3" and `test_assumptions.py` belong to
the first version.

**Numbers that the scripts here do not make.** Some numbers of the report come from that first, longer code: the real plate
with an unknown width or size, the held-back sensors for the eight widths, and everything under "tried and not kept".

**The published example.** The last check and figure 8 of the report compare a run of the code of Alghamdi et al. with one
formula. That code carries no licence. So the numbers of its run, and the script that reads them, are left out of this
repository; figure 8 shows the result as a picture. `plots.py` draws figures 1 to 7.

## Sources

- J. Wang and N. Zabaras, *Hierarchical Bayesian models for inverse problems in heat conduction*, Inverse Problems 21 (2005) 183.
- J. P. Kaipio and C. Fox, *The Bayesian framework for inverse problems in heat transfer*, Heat Transfer Engineering 32 (2011) 718.
- A. M. A. Alghamdi et al., *CUQIpy: II. Computational uncertainty quantification for PDE-based inverse problems in Python*, Inverse Problems 40 (2024) 045010.
- A. Wirgin, *The inverse crime*, arXiv:math-ph/0401050 (2004).
