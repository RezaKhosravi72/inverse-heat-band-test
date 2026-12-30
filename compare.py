"""The same posterior from three methods: a check of the sum over the list.

    python compare.py      one to two minutes, most of it NUTS; needs pymc and arviz. Numbers on the screen and in results/compare.npz

    1. the sum over the list of noise levels, as in heat.py: the reference, without random numbers
    2. Gibbs sampling: the coefficients given the noise level, then the noise level given the coefficients, in turn
    3. NUTS in PyMC
"""
import time
from pathlib import Path

import arviz as az
import numpy as np
import pymc as pm

exec(Path("heat.py").read_text(encoding="utf-8").split("# --- 5. ")[0])    # settings, data, physics and Bayes of heat.py

# --- 1. the reference: the real readings, noise level unknown, errors not related
start = time.time()
log_weight, means, covs = fit(G, u, x, y, SIGMAS, [0])
ref_mean, ref_sd = together(weights(log_weight), *on_the_wall(means, covs, line))
out = {"line": line, "ref_mean": ref_mean, "ref_sd": ref_sd, "sum_seconds": time.time() - start}
print(f"sum over the list   {out['sum_seconds']:6.2f} s")


def report(name, walls, sigma, seconds):
    """walls (chains, draws, 101) and sigma (chains, draws) of a sampler, against the reference."""
    mean, sd = walls.mean((0, 1)), walls.std((0, 1))
    count = min(float(az.ess(sigma)), *(float(az.ess(walls[:, :, k])) for k in range(10, 91, 10)))     # samples that count
    rhat = max(float(az.rhat(sigma)), *(float(az.rhat(walls[:, :, k])) for k in range(10, 91, 10)))
    out.update({f"{name}_mean": mean, f"{name}_sd": sd, f"{name}_seconds": seconds, f"{name}_count": count, f"{name}_rhat": rhat,
                f"{name}_sigma": sigma.ravel()})
    print(f"{name:18s} {seconds:6.1f} s   wall differs by at most {np.abs((mean - ref_mean) / ref_sd)[middle].max():.3f} standard deviations, "
          f"its standard deviation by a factor {(sd / ref_sd)[middle].min():.3f} to {(sd / ref_sd)[middle].max():.3f}, "
          f"R-hat {rhat:.3f}, {count:.0f} samples that count")


# --- 2. Gibbs sampling on the same list
def gibbs(seed, draws=5000, warm=500):
    """One chain: the walls (draws, 101) and the noise levels (draws,)."""
    rng = np.random.default_rng(seed)
    k = rng.integers(len(SIGMAS))                                        # the place of the noise level on the list
    walls, sigma = np.zeros((draws, len(line))), np.zeros(draws)
    for step in range(-warm, draws):
        a = means[k] + np.linalg.cholesky(covs[k]) @ rng.normal(size=N_BUMPS)      # the coefficients, given the noise level
        misfit = np.sum((u - G @ a) ** 2)
        k = rng.choice(len(SIGMAS), p=weights(-len(u) * np.log(SIGMAS) - 0.5 * misfit / SIGMAS**2 + log_prior(SIGMAS)))
        if step >= 0:
            walls[step], sigma[step] = bumps(line) @ a, SIGMAS[k]
    return walls, sigma


start = time.time()
chains = [gibbs(seed) for seed in range(4)]
report("Gibbs", np.array([c[0] for c in chains]), np.array([c[1] for c in chains]), time.time() - start)

# --- 3. NUTS in PyMC: the same model, with the noise level as a continuous unknown
start = time.time()
with pm.Model():
    sigma = pm.HalfNormal("sigma", NOISE_PRIOR)
    a = pm.Normal("a", 0, PRIOR_SD, shape=N_BUMPS)
    pm.Normal("reading", pm.math.dot(G, a), sigma, observed=u)
    idata = pm.sample(1000, tune=1500, chains=4, cores=4, target_accept=0.95, random_seed=1, progressbar=False)
report("NUTS", idata.posterior["a"].values @ bumps(line).T, idata.posterior["sigma"].values, time.time() - start)
print("NUTS: divergences", int(idata.sample_stats["diverging"].sum()))
np.savez("results/compare.npz", **out)
