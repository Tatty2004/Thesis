"""Evaluation of Cucurucho policies (DESIGN.md "Evaluation"; derivations and gate numbers in NOTES-eval.md):
Monte Carlo best response per seat, NashConv / heads-up exploitability with 95% CIs (plug-in and
cross-fitted split estimates), round robin with common random numbers, baselines."""
from .baselines import ConstantPolicy, FlopMadeHand, resolve_policy  # noqa: F401
from .br import br_gains, nash_conv  # noqa: F401
from .estimators import hero_estimates, mean_ci  # noqa: F401
