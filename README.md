# An uncertainty band under wrong assumptions

**A 90 % band should contain the true value in 90 % of the cases. I test whether it still does when the model behind it is wrong, and whether the measurements can repair it.**

![Share of the true wall inside the 90 % band, for seven cases](figures/3_tests.png)

*Each row is a test on 2000 simulated plates with one wrong assumption (the first row has none). Open circles: the model of the first project. Filled circles: the extended model of step 4. The shaded range is the target.*

## Problem

A [first project](https://github.com/RezaKhosravi72/Bayesian-Inference-for-an-Inverse-Heat-Conduction-Problem) inferred the unknown temperature of a wall from 100 sensors inside a plate. Its model fixed the noise level, the independence of the errors and the smoothness of the wall. In practice, each of these can be wrong.

## Method

1. **Simulate.** Make 2000 plates with a known wall, and break one assumption.
2. **Fit.** Infer the wall with a model that does not know about the change.
3. **Count.** How much of the true wall lies inside the 90 % band?
4. **Extend.** Infer the noise level and the correlation of the errors from the measurements too, and count again.

## Results

**Wrong about the errors: repaired.** With twice the noise, the share inside the band rises from 63 % to 91 %.

**Wrong about the wall: not repaired.** Heat conduction smooths out fine detail, so the measurements cannot show how much of it the wall has. The film shows this on the real plate.

![The fitted wall for wider and wider Gaussian functions](animations/width.gif)

*The wall is a sum of Gaussian functions ("bumps"). The measurements prefer wide ones (right). The band then becomes too narrow, and true values fall outside (left).*

## Run

```bash
pip install -r requirements.txt
python heat.py      # the real plate, a few seconds
python tests.py     # the simulated plates, some minutes
python plots.py     # the figures
```

## Read more

- [Report](report/report.pdf) (4 pages): all tests, the real plate and a published example
- [Notebook](band_test.ipynb): the project in small steps
- [Details](DETAILS.md): the model, the checks and the sources

The data come from a coding challenge on Bayesian inference. Author: Reza Khosravi. [Statement of tools](TOOLS.md).
