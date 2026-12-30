"""Made-up plates on which one assumption at a time is wrong. How often is the true wall inside the 90 % band?

    python tests.py      seven cases, 2000 plates each, five models (some minutes); numbers on the screen and in results/tests.npz

The tests use the code of heat.py itself: its parts 1 to 4 are run first.
"""
from pathlib import Path

import numpy as np

exec(Path("heat.py").read_text(encoding="utf-8").split("# --- 5. ")[0])    # settings, data, physics and Bayes of heat.py

# --- 1. settings
T = 2000                                   # made-up plates per case
PRIOR_SDS = np.geomspace(0.03, 4.0, 24)    # the size of the bumps as an unknown; its prior is half-normal with scale 1
CASES = ["nothing wrong", "more noise", "related errors", "narrower bumps", "larger wall", "wall of sines", "sensors elsewhere"]
MODELS = {                                 # the lists of: noise level, length, width, size
    "first version": ([SIGMA], [0], [WIDTH], [PRIOR_SD]),
    "noise": (SIGMAS, [0], [WIDTH], [PRIOR_SD]),
    "noise and length": (SIGMAS, LENGTHS, [WIDTH], [PRIOR_SD]),
    "noise and width": (SIGMAS, [0], WIDTHS, [PRIOR_SD]),
    "noise and size": (SIGMAS, [0], [WIDTH], PRIOR_SDS)}
edge = np.linspace(0, 1, N_GRID + 2)


# --- 2. the made-up plates
def plates(case):
    """True walls on the line, shape (T, 101), and readings, shape (T, 100). Every case has the same heights and noise."""
    rng, extra = np.random.default_rng(1), np.random.default_rng(2)
    heights = rng.normal(0, PRIOR_SD, (T, N_BUMPS)) * (2 if case == "larger wall" else 1)
    noise = SIGMA * rng.normal(0, 1, (T, len(x))) * (2 if case == "more noise" else 1)
    width = 0.10 if case == "narrower bumps" else WIDTH
    walls, readings = heights @ bumps(line, width).T, heights @ forward_matrix(x, y, width).T
    if case == "related errors":           # errors of sensors closer than about 0.1 are alike
        noise = noise @ np.linalg.cholesky(related(x, y, 0.1)).T
    if case == "wall of sines":            # 20 sine waves, wave i with a height of about 1 / i^1.5; solved on a finer grid
        waves, fine = np.arange(1, 21), np.linspace(0, 1, 2 * N_GRID + 2)
        size = np.sqrt(np.mean(walls[:, middle] ** 2))                   # as large as the walls of the other cases
        heights = extra.normal(0, 1, (T, 20)) / waves**1.5
        walls = heights @ np.sin(np.pi * np.outer(waves, line))
        heights *= size / np.sqrt(np.mean(walls[:, middle] ** 2))
        walls = heights @ np.sin(np.pi * np.outer(waves, line))
        readings = heights @ np.array([read_sensors(solve_plate(np.sin(np.pi * i * fine), 2 * N_GRID), x, y) for i in waves])
    if case == "sensors elsewhere":        # every sensor is 0.01 away from its place, in a random direction
        angle = extra.uniform(0, 2 * np.pi, (T, len(x)))
        alone = np.array([solve_plate(b) for b in bumps(edge).T])       # (15, 42, 42): the plate of each bump alone
        readings = np.array([read_sensors(np.tensordot(h, alone, 1), x + 0.01 * np.cos(a), y + 0.01 * np.sin(a))
                             for h, a in zip(heights, angle)])
    return walls, readings + noise


# --- 3. one model on all plates of a case
def coverage(walls, readings, sigmas, lengths, widths, prior_sds):
    """Share of the plates with the true wall inside the 90 % band, at each position, and the mean standard deviation of the wall."""
    log_weight, means, shapes, sds = [], [], [], []
    for width in widths:
        G, B = forward_matrix(x, y, width), bumps(line, width)
        for prior_sd in prior_sds:
            part = fit(G, readings.T, x, y, sigmas, lengths, prior_sd)   # all plates at once: the means have the shape (pairs, 15, T)
            log_weight += list(part[0] - 0.5 * prior_sd**2 + np.log(prior_sd))     # the prior of the size
            means += list(part[1])
            sds += list(np.sqrt(np.einsum("ij,pjk,ik->pi", B, part[2], B)))
            shapes += [B] * len(part[0])
    weight = weights(np.array(log_weight))                               # (pairs, T)
    share, total, square = 0, 0, 0
    for w, mean, B, sd in zip(weight[:, :, None], means, shapes, sds):   # the sum of normal distributions, pair by pair
        f = (B @ mean).T                                                 # (T, 101): the wall of every plate for this pair
        share += w * ndtr((walls - f) / sd)
        total += w * f
        square += w * (sd**2 + f**2)
    return inside(share).mean(0), np.sqrt(square - total**2)[:, middle].mean()


# --- 4. every case with every model
if __name__ == "__main__":
    inside_band, wall_sd = np.zeros((len(CASES), len(MODELS), len(line))), np.zeros((len(CASES), len(MODELS)))
    examples = np.zeros((len(CASES), 3, len(line)))                      # three walls of every case, for a figure
    print(f"{'true wall inside the 90 % band, in %':38s}" + "".join(f"{name:>18s}" for name in MODELS))
    for i, case in enumerate(CASES):
        walls, readings = plates(case)
        examples[i] = walls[:3]
        for j, lists in enumerate(MODELS.values()):
            inside_band[i, j], wall_sd[i, j] = coverage(walls, readings, *lists)
        print(f"{case:38s}" + "".join(f"{100 * v:18.1f}" for v in inside_band[i].mean(1)))
    print("standard deviation of the wall, case 'nothing wrong': " + "  ".join(f"{v:.4f}" for v in wall_sd[0]))
    np.savez("results/tests.npz", cases=CASES, models=list(MODELS), inside=inside_band, wall_sd=wall_sd, line=line, examples=examples)
