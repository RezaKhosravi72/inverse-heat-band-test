"""Find the temperature along one wall of a square plate from 100 noisy temperatures inside it, without knowing the noise.

The first version took the noise level as known and the errors of the sensors as independent.
Here both are unknown. Each gets a list of values, and the posterior is a sum over the lists.

    python heat.py      the 100 real readings, in a few seconds; numbers on the screen and in results/heat.npz
    python tests.py     made-up plates on which one assumption at a time is wrong
    python plots.py     the figures
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr                                # ndtr: the cumulative normal distribution

# --- 1. settings
N_GRID = 40            # inner grid points per direction
N_BUMPS = 15           # unknown coefficients: one bump function each
WIDTH = 0.15           # standard deviation of a bump, in units of the side of the plate
SENSOR = 0.03          # a sensor averages the plate over this distance
PRIOR_SD = 0.5         # prior standard deviation of each coefficient
SIGMA = 0.02           # the noise level that the first version took as known
SIGMAS = np.geomspace(0.008, 0.08, 80)     # the noise level as an unknown: the values that are tried
LENGTHS = np.linspace(0, 0.15, 7)          # the length over which the errors of two sensors are related; 0: not related
NOISE_PRIOR = 0.05     # prior of the noise level: half-normal with this scale
WIDTHS = np.linspace(0.05, 0.40, 71)       # other widths of the bumps, for part 7
rng = np.random.default_rng(1)

# --- 2. the data
data = np.load("data/measurements.npz")
x, y, u = data["x_meas"], data["y_meas"], data["u_meas"]
y_true, f_true = data["f_true_y"], data["f_true_vals"]      # ten true wall values: used in parts 6 and 7 only
centres = np.linspace(0, 1, N_BUMPS)
line = np.linspace(0, 1, 101)
middle = (line > 0.1) & (line < 0.9)


def bumps(y, width=WIDTH):
    """Value of every bump function at the positions y, shape (len(y), N_BUMPS)."""
    return np.exp(-0.5 * ((np.asarray(y)[:, None] - centres) / width) ** 2)


# --- 3. the physics: steady heat conduction, Laplace equation with the wall temperature at x = 0
def solve_plate(wall, n=N_GRID):
    """Temperature on the grid (x, y), edges included; the other three walls are at zero."""
    second = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n))        # second difference in one direction
    laplace = sp.kron(second, sp.eye(n)) + sp.kron(sp.eye(n), second)    # sum over both directions
    rhs = np.zeros((n, n))
    rhs[0] = -wall[1:-1]                                                 # the known neighbour at x = 0
    plate = np.zeros((n + 2, n + 2))
    plate[0] = wall
    plate[1:-1, 1:-1] = spla.spsolve(laplace.tocsc(), rhs.ravel()).reshape(n, n)
    return plate


def read_sensors(plate, x, y):
    """What sensors at (x, y) show: a weighted mean of the grid temperatures around each sensor."""
    grid = np.linspace(0, 1, len(plate))
    wx = np.exp(-0.5 * ((grid - x[:, None]) / SENSOR) ** 2)
    wy = np.exp(-0.5 * ((grid - y[:, None]) / SENSOR) ** 2)
    wx, wy = wx / wx.sum(1, keepdims=True), wy / wy.sum(1, keepdims=True)
    return np.einsum("ki,ij,kj->k", wx, plate, wy)


def forward_matrix(x, y, width=WIDTH, n=N_GRID):
    """The equation is linear, so the sensors read G @ coefficients. Column j: only bump j, with height one."""
    edge = np.linspace(0, 1, n + 2)
    return np.column_stack([read_sensors(solve_plate(b, n), x, y) for b in bumps(edge, width).T])


G = forward_matrix(x, y)                                                 # (100 sensors, 15 coefficients)


# --- 4. Bayes: for one noise level and one length the posterior is normal; for unknown ones it is a sum of normals
def related(x, y, length):
    """K: how strongly the errors of two sensors are related. 1 for a sensor with itself, smaller with the distance."""
    away = np.hypot(x[:, None] - x, y[:, None] - y)
    return np.eye(len(x)) if length == 0 else np.exp(-0.5 * (away / length) ** 2) + 1e-6 * np.eye(len(x))


def posterior(G, u, sigma=SIGMA, K=None, prior_sd=PRIOR_SD):
    """Mean and covariance of the coefficients, for one noise level and one K."""
    Ki = np.eye(len(G)) if K is None else np.linalg.inv(K)
    precision = G.T @ Ki @ G / sigma**2 + np.eye(G.shape[1]) / prior_sd**2      # data information + prior information
    cov = np.linalg.inv(precision)
    return cov @ G.T @ Ki @ u / sigma**2, cov


def evidence(G, u, sigma, K, prior_sd=PRIOR_SD):
    """Logarithm of the probability of the readings for one noise level and one K, whatever the wall is."""
    spread = sigma**2 * K + prior_sd**2 * G @ G.T                        # the covariance of the readings, before they are seen
    root = np.linalg.cholesky(spread)
    return -0.5 * np.sum(np.linalg.solve(root, u) ** 2, axis=0) - np.log(np.sqrt(2 * np.pi) * np.diag(root)).sum()


def log_prior(sigma):
    """Logarithm of the prior of a noise level: half-normal. The list has a constant ratio, which gives the factor sigma."""
    return -0.5 * (sigma / NOISE_PRIOR) ** 2 + np.log(sigma)


def fit(G, u, x, y, sigmas=SIGMAS, lengths=LENGTHS, prior_sd=PRIOR_SD):
    """One normal posterior for every pair (length, noise level), and the logarithm of the weight of the pair."""
    log_weight, means, covs = [], [], []
    for length in lengths:
        K = related(x, y, length)
        for sigma in sigmas:
            mean, cov = posterior(G, u, sigma, K, prior_sd)
            log_weight.append(evidence(G, u, sigma, K, prior_sd) + log_prior(sigma))
            means.append(mean)
            covs.append(cov)
    return np.array(log_weight), np.array(means), np.array(covs)


def weights(log_weight):
    """Weights that sum to one."""
    weight = np.exp(log_weight - np.max(log_weight, axis=0))
    return weight / weight.sum(0)


def on_the_wall(means, covs, y, width=WIDTH):
    """Mean and standard deviation of the wall temperature at the positions y, one row for every pair."""
    B = bumps(y, width)
    return means @ B.T, np.sqrt(np.einsum("ij,pjk,ik->pi", B, covs, B))


def together(weight, mean, sd):
    """Mean and standard deviation of the sum of the normal distributions."""
    total = weight @ mean
    return total, np.sqrt(weight @ (sd**2 + mean**2) - total**2)


def below(weight, mean, sd, value):
    """Posterior probability that the temperature is below a value: the sum of the normal distributions."""
    return weight @ ndtr((value - mean) / sd)


def band(weight, mean, sd):
    """The 90 % band: at each position the two temperatures with 5 % and 95 % of the probability below them."""
    return [np.array([brentq(lambda t: below(weight, m, s, t) - q, -9, 9) for m, s in zip(mean.T, sd.T)]) for q in (0.05, 0.95)]


def inside(share_below):
    """Is a value inside its 90 % band? Yes if between 5 % and 95 % of the probability is below it."""
    return (share_below > 0.05) & (share_below < 0.95)


def held_back(G, u, x, y, sigmas, lengths):
    """Every sensor is held back once, in five groups, and predicted from the others: the probability below each reading."""
    share = np.zeros(len(u))
    for out in (group == k for k in range(5)):
        log_weight, part = [], []
        for length in lengths:
            K = related(x, y, length)
            for sigma in sigmas:
                spread = sigma**2 * K + PRIOR_SD**2 * G @ G.T                # the covariance of all 100 readings
                carry = spread[out][:, ~out] @ np.linalg.inv(spread[~out][:, ~out])     # from the kept readings to the others
                sd = np.sqrt(np.diag(spread[out][:, out] - carry @ spread[~out][:, out]))
                part.append(ndtr((u[out] - carry @ u[~out]) / sd))
                log_weight.append(evidence(G[~out], u[~out], sigma, K[~out][:, ~out]) + log_prior(sigma))
        share[out] = weights(np.array(log_weight)) @ np.array(part)
    return share


# --- 5. the fit: the first version, then the noise level unknown, then also the length unknown
def summary(G, sigmas, lengths, width=WIDTH):
    """Fit the real readings. Returns the wall on the line with its 90 % band, and what else the tests and the figures need."""
    log_weight, means, covs = fit(G, u, x, y, sigmas, lengths)
    weight = weights(log_weight)
    f_mean, f_sd = on_the_wall(means, covs, line, width)
    mean, sd = together(weight, f_mean, f_sd)
    low, high = band(weight, f_mean, f_sd)
    true = inside(below(weight, *on_the_wall(means, covs, y_true, width), f_true))     # the ten true values: inside the band?
    return {"mean": mean, "sd": sd, "low": low, "high": high, "true": true, "weight": weight, "evidence": logsumexp(log_weight),
            "coefficients": weight @ means}


models = {"first": ("first version", [SIGMA], [0]), "noise": ("noise level unknown", SIGMAS, [0]),
          "both": ("noise level and length unknown", SIGMAS, LENGTHS)}
res = {key: summary(G, sigmas, lengths) for key, (_, sigmas, lengths) in models.items()}
for key, (name, _, _) in models.items():
    print(f"{name}: standard deviation of the wall {res[key]['sd'][middle].mean():.4f}")
p = res["both"]["weight"].reshape(len(LENGTHS), len(SIGMAS))           # the probability of every pair (length, noise level)
p_sigma, p_length = p.sum(0), p.sum(1)
sigma_median, sigma_low, sigma_high = np.interp([0.5, 0.05, 0.95], np.cumsum(p_sigma) - p_sigma / 2, SIGMAS)
print(f"noise level: {sigma_median:.4f}, with 90 % between {sigma_low:.4f} and {sigma_high:.4f}; the first version took {SIGMA}")
print(f"length over which errors are related: probability {p_length[:2].sum():.2f} that it is {LENGTHS[1]:.3f} or less, "
      f"which is far below the distance between two sensors")

# --- 6. two tests on the real data: held-back sensors, and the ten true wall values
group = rng.permutation(len(u)) % 5                                      # every sensor is held back once
for key, (name, sigmas, lengths) in models.items():
    res[key]["held"] = held_back(G, u, x, y, sigmas, lengths)
    print(f"{name}: held-back sensors inside their 90 % band {inside(res[key]['held']).sum()} of {len(u)}, "
          f"true wall values inside {res[key]['true'].sum()} of {len(f_true)}")

# --- 7. what the readings cannot determine: the width of the bumps (noise level unknown, errors not related)
by_width = [summary(forward_matrix(x, y, width), SIGMAS, [0], width) for width in WIDTHS]
probable = np.exp([r["evidence"] - by_width[20]["evidence"] for r in by_width])      # against the width 0.15 of the first version
for k in (6, 10, 14, 20, 30, 40, 50, 70):
    print(f"width {WIDTHS[k]:.2f}: the readings are {probable[k]:5.2f} times as probable as with 0.15, "
          f"standard deviation of the wall {by_width[k]['sd'][middle].mean():.4f}, true wall values inside {by_width[k]['true'].sum()} of {len(f_true)}")

# --- 8. why: the readings determine only some combinations of the coefficients
_, strength, _ = np.linalg.svd(G, full_matrices=False)
determined = np.sum(1 - 1 / (1 + (PRIOR_SD * strength / sigma_median) ** 2))
print(f"the 100 sensors determine about {determined:.1f} of the {N_BUMPS} combinations; the width and the prior decide the others")

np.savez("results/heat.npz", x=x, y=y, u=u, y_true=y_true, f_true=f_true, line=line, group=group, sigmas=SIGMAS, lengths=LENGTHS,
         widths=WIDTHS, p_sigma=p_sigma, p_length=p_length, sigma=[sigma_median, sigma_low, sigma_high], determined=determined,
         probable=probable, **{f"{key}_{part}": value for key, r in res.items() for part, value in r.items()},
         **{f"width_{part}": np.array([r[part] for r in by_width]) for part in ("mean", "sd", "low", "high", "true", "coefficients")})
