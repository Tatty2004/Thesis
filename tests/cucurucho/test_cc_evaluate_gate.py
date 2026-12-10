"""Eval's gate (DESIGN.md): on SmallDeckHU the estimators reproduce the exact exploitability.

Exact mode (every hero, every opponent hand, every runout) must match to rounding; sampled mode must
bracket it between the split (biased down) and plug-in (biased up) estimates, within their CIs."""
import pytest

from cucurucho.evaluate import nash_conv
from cucurucho.evaluate.baselines import ConstantPolicy, FlopMadeHand
from cucurucho.evaluate.games import SmallDeckGame
from cucurucho.exact import SmallDeckHU


@pytest.fixture(scope="module")
def small():
    return SmallDeckHU()


@pytest.mark.parametrize("policy", [FlopMadeHand(2), ConstantPolicy(0.5, "random")], ids=["flop_made", "random"])
def test_exact_mode_matches_exact_exploitability(small, policy):
    exact = small.evaluate(policy)
    est = nash_conv(policy, 2, hero_samples="all", M="all", game=SmallDeckGame(device="cpu"))
    assert est["seats"][0]["exact"]
    assert abs(est["exploitability"] - exact["exploitability"]) < 1e-5
    assert abs(est["seats"][0]["value"] - exact["value0"]) < 1e-5
    assert abs(est["value_sum"]) < 1e-5


def test_sampled_mode_brackets_exact(small):
    policy = FlopMadeHand(2)
    exact = small.exploitability(policy)
    est = nash_conv(policy, 2, hero_samples=400, M=64, game=SmallDeckGame(device="cpu"), seed=3)
    lo = est["exploitability_split"] - est["exploitability_split_ci"]
    hi = est["exploitability"] + est["exploitability_ci"]
    assert lo <= exact <= hi, (lo, exact, hi)
