"""Exactly solvable Cucurucho games: the oracles every learner is graded on (PLAN.md gates 1 and 2).

- enum.py: brute force over the 2^n action vectors (the reference for core's profile.action_values).
- hu.py: any two-seat game on a finite list of deals: value, best responses, exploitability,
  the sequence-form LP (HiGHS) and DCFR.
- three.py: any three-seat game with independent hand lists: action values, NashConv, tabular CFR and
  fictitious play.
- small_hu.py: SmallDeckHU, the 21-card heads-up game (gate 1).
- pools3.py: Pools3, the 3-player game on disjoint card pools (gate 2).
- table.py: TablePolicy (bet probabilities looked up by hand), and reading any Policy into tables.
- gate.py: `python -m cucurucho.exact.gate --game small_hu|pools3 --policy DIR`.
"""
from .hu import HUGame  # noqa: E402,F401
from .pools3 import Pools3  # noqa: E402,F401
from .small_hu import SmallDeckHU  # noqa: E402,F401
from .table import TablePolicy, read_table  # noqa: E402,F401
from .three import ThreeGame  # noqa: E402,F401
