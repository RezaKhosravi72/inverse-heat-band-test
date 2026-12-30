# Is the band still right when an assumption is wrong?

The [first version](https://github.com/RezaKhosravi72/Bayesian-Inference-for-an-Inverse-Heat-Conduction-Problem) of this project found the unknown temperature of a wall from 100 sensors inside a plate, with a 90 % band. That band is right only if the assumptions hold. Here each assumption is made wrong on purpose, on 2000 made-up plates, and I count how often the true wall is inside the band.

## Wrong about the noise: the readings repair it

![The band with a known and with an unknown noise level](animations/counting.gif)

*The noise is twice as large as assumed. With a fixed noise level the band holds the true wall in 63 % of the cases. With an unknown noise level it is 91 %.*

## Wrong about the wall: the readings cannot repair it

![The real plate, fitted with narrow and with wide bumps](animations/width.gif)

*The real plate. The readings prefer wide bumps, but the band is then too narrow for the true values.*

The reason is that the 100 sensors determine only about six of the fifteen unknowns. What decides the others must come from outside the readings.

## Run it

```bash
pip install -r requirements.txt
python heat.py       # the real plate, a few seconds
python tests.py      # the made-up plates, some minutes
python plots.py      # the figures
```

## Read more

- [The report](report/report.pdf): all seven tests, the real plate and the checks
- [Details](DETAILS.md): the model in a table, the checks, what is left out, and the sources
- [The plan](PLAN.md), written before the first run

The data come from a coding challenge on Bayesian inference.

Author: Reza Khosravi. Tools: [TOOLS.md](TOOLS.md).
