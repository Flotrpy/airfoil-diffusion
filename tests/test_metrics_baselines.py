"""Metrics and baselines with analytic stand-ins for the solver, so every number
below can be checked by hand. No NeuralFoil, no training."""
import math

import numpy as np

from afd import baselines, metrics


class Identity:
    """Pretends CL = params[0] and CD = params[1]; always converges."""

    def polar(self, params, Re, alphas):
        n = len(alphas)
        return {"CL": np.full(n, params[0]), "CD": np.full(n, params[1]), "ok": np.ones(n, bool)}


class Broken:
    """A solver that never converges: every design counts as infeasible."""

    def polar(self, params, Re, alphas):
        n = len(alphas)
        return {"CL": np.full(n, np.nan), "CD": np.full(n, np.nan), "ok": np.zeros(n, bool)}


def pad(cl_cd):
    """(n, 2) CL/CD -> (n, 11) shape parameters carrying them in the first two slots."""
    out = np.zeros((len(cl_cd), 11))
    out[:, :2] = cl_cd
    return out


TARGETS = np.array([[2e5, 4.0, 0.80, 0.020], [3e5, 6.0, 1.00, 0.030], [2.5e5, 2.0, 0.50, 0.015]])


def test_n95_edge_cases_and_formula():
    assert metrics.n95(0) == float("inf")
    assert metrics.n95(1) == 1.0
    assert math.isclose(metrics.n95(0.5), math.log(0.05) / math.log(0.5))
    assert metrics.n95(0.9) < metrics.n95(0.5) < metrics.n95(0.1)


def test_conditioning_slope_recovers_a_line_and_needs_three_points():
    x = np.linspace(0.2, 1.2, 6)
    assert math.isclose(metrics.conditioning_slope(x, 2 * x + 1), 2.0)
    assert math.isclose(metrics.conditioning_slope(x, x), 1.0)
    assert math.isnan(metrics.conditioning_slope(x[:2], x[:2]))


def test_mmd_is_small_for_one_distribution_and_large_for_two():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(300, 4))
    b = rng.normal(size=(300, 4))
    shifted = rng.normal(loc=3.0, size=(300, 4))
    assert abs(metrics.mmd(a, b)) < 0.05
    assert metrics.mmd(a, shifted) > 10 * abs(metrics.mmd(a, b))


def test_single_shot_perfect_and_wrong_predictions():
    perfect = metrics.single_shot(lambda t: pad(t[:, 2:4]), Identity(), TARGETS)
    assert perfect["p_single_trial"] == 1.0
    assert perfect["infeasible_share"] == 0.0
    assert perfect["rel_rmse_CL"] == 0.0

    off = metrics.single_shot(lambda t: pad(t[:, 2:4] * 1.5), Identity(), TARGETS)
    assert off["p_single_trial"] == 0.0
    assert math.isclose(off["rel_rmse_CL"], 0.5)

    dead = metrics.single_shot(lambda t: pad(t[:, 2:4]), Broken(), TARGETS)
    assert dead["infeasible_share"] == 1.0
    assert dead["p_single_trial"] == 0.0


def test_tolerances_are_one_percent_lift_and_five_percent_drag():
    # 0.9% off in CL and 4.9% off in CD is a hit; 1.1% off in CL is not.
    inside = pad(np.array([[0.80 * 1.009, 0.020 * 1.049]] * 3))
    outside = pad(np.array([[0.80 * 1.011, 0.020]] * 3))
    one = TARGETS[:1].repeat(3, axis=0)
    assert metrics.single_shot(lambda t: inside, Identity(), one)["p_single_trial"] == 1.0
    assert metrics.single_shot(lambda t: outside, Identity(), one)["p_single_trial"] == 0.0


def test_trial_protocol_counts_hits_and_failures():
    hit = metrics.trial_protocol(lambda c: pad(c[:, 2:4]), Identity(), TARGETS, max_trials=10)
    assert hit["p_single_trial"] == 1.0 and hit["N95"] == 1.0
    assert hit["mean_trials_to_tolerance"] == 1.0
    assert hit["share_hit_within_10"] == 1.0 and hit["failure_rate"] == 0.0

    miss = metrics.trial_protocol(lambda c: pad(c[:, 2:4] * 2), Identity(), TARGETS, max_trials=10)
    assert miss["p_single_trial"] == 0.0 and miss["N95"] == float("inf")
    assert miss["mean_trials_to_tolerance"] == 10  # gave up after the maximum

    dead = metrics.trial_protocol(lambda c: pad(c[:, 2:4]), Broken(), TARGETS, max_trials=5)
    assert dead["failure_rate"] == 1.0 and math.isnan(dead["best_rel_rmse_CL"])


def test_nearest_neighbour_returns_the_training_airfoil_for_a_training_condition():
    rng = np.random.default_rng(1)
    c, x = rng.normal(size=(40, 4)), rng.normal(size=(40, 11))
    nn = baselines.NearestNeighbour().fit(c, x)
    assert np.allclose(nn.predict(c), x)
    assert nn.predict(c[:5] + 1e-6).shape == (5, 11)


def test_linear_modes_recovers_an_exactly_linear_map():
    rng = np.random.default_rng(2)
    c = rng.normal(size=(200, 4))
    w = rng.normal(size=(4, 11))
    x = c @ w + 0.3
    pred = baselines.LinearModes(ridge=1e-9).fit(c, x).predict(c[:20])
    assert np.allclose(pred, x[:20], atol=1e-4)
