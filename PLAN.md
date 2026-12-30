# The heat project, second version: the plan

Written on 29 December 2026, before any run. The limits for success are fixed here and are not changed afterwards.

## The question

The first version gives the wall temperature with a 90 % band. **Can this band still be trusted when an assumption of the
model is wrong, and which change repairs it?**

**How it is measured.** Make 2000 plates with a known wall. Fit each one. Count how often the true wall lies inside the
90 % band. This share is the **coverage**. It should be 90 %. Here, **in range** means 85 to 95 %.

**What is known already** (appendix, review 3). The band is right when all assumptions hold. It is too narrow when the
true noise is larger, when the errors of neighbouring sensors are related, and when the true wall has finer detail than
the bumps of the model. An unknown noise level repairs only the first of these.

## The model, and the four changes that are tried

The readings are `u = G(w) a + error`. The wall is a sum of 15 bumps of width `w` with heights `a`.

| | Now fixed at | Becomes an unknown with the prior | Integrated over |
|---|---|---|---|
| noise level `sigma` | 0.02 | half-normal, scale 0.05 | 40 values |
| width of the bumps `w` | 0.15 | uniform from 0.05 to 0.40 | 71 values |
| prior standard deviation of the heights `p` | 0.5 | half-normal, scale 1 | 18 values |
| correlation length of the errors | 0 | 0 to 0.15, equal weights | 7 values |

For fixed values of these four, the posterior of the heights is the closed formula of the first version. So each change
is a sum over a list of values, weighted by their posterior probability. No sampler is needed.

**The rule for keeping a change.** A change stays in the short version if it brings the coverage of its own case into
the range, keeps every case that was in range there, and widens the band of the case without any error by less than
20 %. All other changes are reported and left out.

## The steps

| | Question | Rests on | What is run | The number that decides | Success |
|---:|---|---|---|---|---|
| 1 | Does the first version give its numbers again? | `heat.py`, `test_assumptions.py` | both scripts, unchanged, on the cluster; then the new test code on the same five cases | largest difference to the saved results; the five known coverages | below 10⁻⁸; within 2 points |
| 2 | Can a published result be reproduced? | Alghamdi et al. (2024), Section 2, figures 4 and 5, pages 13 to 17 | the authors' code (50 000 samples for each of four cases); then our own solver with the closed formula, on the authors' data | difference of the posterior means in posterior standard deviations; ratio of the widths of the 95 % intervals | below 0.2; 0.9 to 1.1; and the two statements of the paper hold (see below) |
| 3 | Does an unknown noise level repair a wrong noise level? | Wang and Zabaras (2005), Eq. 21, pages 189 and 190, and Eq. 32, page 194; Kaipio and Fox (2011), Section 8.4, page 39 | case B | coverage | B in range, A stays in range |
| 4 | Does an unknown width repair a wall that is finer or smoother than assumed? | Wang and Zabaras, Eq. 15 and 18 to 19, pages 187 to 189, and Section 5.1, page 193: the scale of the prior gets a prior of its own | cases C1, C2, C3 | coverage | all three in range |
| 5 | Does an unknown prior standard deviation repair walls that are larger than assumed? | the same pages | case D | coverage | D in range |
| 6 | Does an unknown correlation length repair related errors? | Kaipio and Fox, Section 8.1, point 3, page 37 | case E | coverage | E in range |
| 7 | What happens with a wall that is not made of bumps? | Wirgin (2004), pages 1 and 2; Alghamdi et al., Eq. 11, page 16 | case F, with the model that step 3 to 6 leave | coverage, point by point, and for the wall averaged over a length of 0.1 | no limit is set: this case has no repair of its own. One remedy is tried: 40 bumps |
| 8 | Do uncertain sensor positions matter? | Wang and Zabaras, Section 5.3, page 195 | case G | coverage | in range: positions stay fixed. Below 85 %: reported as an open weak point |
| 9 | Do three methods give the same posterior? | Wang and Zabaras, Algorithm IV, pages 194 and 195; notebook of the CUQI book, Section 1.3 | the final model on the 100 real readings: sum over the lists (the reference), Gibbs sampling, NUTS in PyMC | difference of the wall in posterior standard deviations; ratio of the band widths; R-hat; effective sample size per second | below 0.1; 0.95 to 1.05; R-hat below 1.01 |
| 10 | Does the final model hold on the real readings? | the first version, part 7 | every sensor held back once; the posterior of the new unknowns; the ten true wall values | held-back readings inside their 90 % interval; true values inside the band | 84 to 96 of 100; at least 8 of 10 |

**The cases.** Each one makes its readings with one changed assumption. The fit does not know about the change.

| | The readings are made with |
|---|---|
| A | all assumptions of the first version |
| B | noise twice as large |
| C1, C2, C3 | bumps of width 0.10, 0.12 and 0.25 |
| D | heights twice as large |
| E | errors related over a length of 0.1 |
| F | a wall that is a sum of 20 sine functions (Alghamdi et al., Eq. 11, decay rate 1.5), computed on a grid twice as fine |
| G | sensors that are displaced by 0.01 in a random direction |

**The two statements of the paper in step 2.** The 95 % interval encloses the exact solution (page 15). With more
noise, fewer coefficients of the expansion are determined (page 17).

**The ten true wall values** are used only for the count in step 10. No setting is chosen with them.

## What the steps rest on, in one line each

- **Wang and Zabaras (2005)**, *Inverse Problems* 21, 183: a hierarchical model for heat conduction. The noise variance
  and the scale of the prior are unknowns with priors of their own, and Gibbs sampling draws them in turn.
- **Kaipio and Fox (2011)**, *Heat Transfer Engineering* 32, 718, Section 8: the kinds of error that a model can have.
  A value such as the noise level should be integrated out, not set to its best estimate (page 39).
- **Alghamdi et al. (2024)**, *Inverse Problems* 40, 045010, Section 2: a heat equation in one dimension with a normal
  prior and normal noise. It has the same closed formula as this project, so it can be checked exactly.
- **Wirgin (2004)**: a test that makes its data with the model of the fit cannot show an error of that model.

Not done, and why: the examples of Wang and Zabaras are not reproduced. Their solver and their random data are not
published, so a difference could not be explained.

## Runs, figures and the short version

- Every run is on the cluster, as independent jobs. Every result is saved to a file. Figures are drawn from the files.
- **Figures:** one message each. The coverage table as one chart; the wall before and after; the posterior of each new
  unknown; the three methods; the published result beside ours. Schematics in TikZ.
- **Animations**, a physical picture beside one chart that draws itself: (1) one made-up plate with a finer wall, and
  the band before and after; (2) the coverage that builds up plate by plate; (3) the sum over the list of widths.
- **The short version:** `heat.py` in numbered parts with the function names of the first version, `plots.py`,
  `tests.py` for the cases, and one comparison script with Gibbs sampling and PyMC. It must give the numbers of the long
  runs. The result files are compared.

## What would make the plan fail

- The readings may say little about the width. Then its posterior stays as wide as its prior, and the band becomes
  wide. This is reported as it is.
- NUTS may have difficulties with the width. Then the sum over the lists stays the result, and the difficulty is shown.
- Case F may stay out of range with every change. Then the limit of the model is stated in the report.
