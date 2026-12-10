"""The fast evaluator against pokerkit and the separately written reference, and the PLO rule cases.

pokerkit's StandardLookup numbers the 7,462 classes exactly as we do (0 = 7-5-4-3-2 offsuit ..
7461 = royal flush), so the checks are equality, not just order."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pytest

from cucurucho import evaluator as E
from cucurucho.cards import parse_cards
from cucurucho.reference import ref_best_any5, ref_plo, ref_rank5

pokerkit = pytest.importorskip("pokerkit")

STD_CLASSES = [1277, 2860, 858, 858, 10, 1277, 156, 156, 10]
STD_HANDS = [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]
WORKERS = 16


def _deck_cards():
    from pokerkit import Card
    return list(Card.parse("".join(r + s for r in "23456789TJQKA" for s in "cdhs")))


def _pk_rank5_chunk(combos):
    from pokerkit.lookups import StandardLookup
    lk, deck = StandardLookup(), _deck_cards()
    return np.array([lk.get_entry([deck[c] for c in row]).index for row in combos], dtype=np.int32)


def _ref_rank5_chunk(combos):
    return [ref_rank5(row) for row in combos]


def _pk_plo_chunk(args):
    from pokerkit import OmahaHoldemHand
    hole, board = args
    deck = _deck_cards()
    return np.array([OmahaHoldemHand.from_game([deck[c] for c in h], [deck[c] for c in b]).entry.index
                     for h, b in zip(hole, board)], dtype=np.int32)


def _ref_plo_chunk(args):
    hole, board = args
    return [ref_plo(h, b) for h, b in zip(hole, board)]


def _pmap(fn, chunks):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, chunks))


@pytest.fixture(scope="module")
def all_combos():
    return np.array(list(combinations(range(52), 5)), dtype=np.int64)


def test_class_counts(all_combos):
    v = E.rank5(all_combos)
    assert v.min() == 0 and v.max() == E.NUM_CLASSES - 1
    cat = E.category(np.arange(E.NUM_CLASSES))
    assert np.bincount(cat, minlength=9).tolist() == STD_CLASSES
    assert np.bincount(E.category(v), minlength=9).tolist() == STD_HANDS
    assert len(np.unique(v)) == E.NUM_CLASSES


def test_colex_index_is_a_bijection(all_combos):
    idx = E.colex5(all_combos[:, ::-1])  # any order
    assert np.array_equal(np.sort(idx), np.arange(E.N5))


@pytest.mark.slow
def test_every_5card_hand_vs_pokerkit(all_combos):
    ours = E.rank5(all_combos)
    pk = np.concatenate(_pmap(_pk_rank5_chunk, np.array_split(all_combos, 64)))
    assert np.array_equal(ours, pk)


@pytest.mark.slow
def test_every_5card_hand_vs_reference(all_combos):
    ref = [t for part in _pmap(_ref_rank5_chunk, np.array_split(all_combos, 64)) for t in part]
    order = {t: i for i, t in enumerate(sorted(set(ref)))}
    assert len(order) == E.NUM_CLASSES
    assert np.array_equal(E.rank5(all_combos), np.array([order[t] for t in ref], dtype=np.int32))


@pytest.fixture(scope="module")
def class_of_ref_tuple():
    """reference tuple -> our class, from one representative per class (all classes covered)."""
    combos = np.array(list(combinations(range(52), 5)), dtype=np.int64)
    v = E.rank5(combos)
    first = np.unique(v, return_index=True)[1]
    return {ref_rank5(combos[i]): int(v[i]) for i in first}


def _random_plo(n, seed):
    rng = np.random.default_rng(seed)
    cards = np.argsort(rng.random((n, 52)), axis=1)[:, :10]
    return cards[:, :5], cards[:, 5:]


def _check_plo_random(n, seed, class_of_ref_tuple):
    hole, board = _random_plo(n, seed)
    ours = E.plo_value(hole, board)
    splits = list(zip(np.array_split(hole, 64), np.array_split(board, 64)))
    pk = np.concatenate(_pmap(_pk_plo_chunk, splits))
    assert np.array_equal(ours, pk), np.flatnonzero(ours != pk)[:5]
    ref = [class_of_ref_tuple[t] for part in _pmap(_ref_plo_chunk, splits) for t in part]
    assert np.array_equal(ours, np.array(ref, dtype=np.int32))


def test_plo_random_vs_pokerkit_and_reference(class_of_ref_tuple):
    _check_plo_random(100_000, 1, class_of_ref_tuple)


@pytest.mark.slow
def test_plo_random_1e6(class_of_ref_tuple):
    _check_plo_random(1_000_000, 2, class_of_ref_tuple)


def plo(h, b):
    return int(E.plo_value(parse_cards(h), parse_cards(b)))


def cat(v):
    return int(E.category(v))


def r5(s):
    return int(E.rank5(parse_cards(s)))


def test_exactly_two_hole_cards():
    # four hearts in hand plus one on the board: no flush (best is the Q-high straight QJ + T98)
    v = plo("AhKhQhJh2c", "Th9c8d3s4h")
    assert cat(v) == 4 and v == r5("QhJhTh9c8d")
    assert ref_best_any5(parse_cards("AhKhQhJh2cTh9c8d3s4h"))[0] == 8  # hold'em would see a royal flush
    # two pairs in hand and no board pair: only one pair plays
    assert cat(plo("JcJdTcTd2s", "9s8h3c4d5h")) == 1
    # three of a kind in hand: only two of them play
    assert cat(plo("AcAdAh2c3d", "9s8h7c4dKh")) == 1
    # two hearts in hand + three on board make a flush
    assert cat(plo("AhKh2c3d4s", "Qh7h2h9c8d")) == 5


def test_exactly_three_board_cards():
    # royal flush on the board, nothing in hand: high card only
    assert cat(plo("2c3d4h5c6d", "AsKsQsJsTs")) == 0
    # board straight doesn't play: AA + 987
    assert plo("AcAd2c2dKs", "9h8c7d6s5h") == r5("AcAd9h8c7d")
    # board quads: three kings + the aces = kings full, not quads
    assert plo("AcAd3c4d5h", "KcKdKhKs2c") == r5("KcKdKhAcAd")
    assert cat(plo("3c4d5h6s7c", "KcKdKhKs2c")) == 3
    # board full house plays only as three of a kind with two hole cards
    assert cat(plo("2c3d4h5s6c", "AcAdAhKcKd")) == 3
    # board flush, no suited hole cards: no flush
    assert cat(plo("2c3d4s5c7d", "AhKhQhJh9h")) != 5


def test_straights():
    wheel, six = plo("Ac2dKsKdQc", "3h4s5cJdTh"), plo("2c6dKsKdQc", "3h4s5cJdTh")
    assert cat(wheel) == 4 and cat(six) == 4 and wheel < six
    assert r5("5c4d3h2sAc") == E._CATEGORY_START[4]  # the lowest straight
    # no wrap-around: Q-K-A-2-3
    assert cat(r5("QcKdAh2s3c")) == 0
    # A2 + QK3 is the only straight-like combination here; it doesn't count (99 + 66 + K is the best)
    assert plo("Ac2d9h9sTc", "QhKs3c6d6s") == r5("9h9s6d6sKs")
    # (A J in hand + K Q T on board is broadway, as it should be)
    assert plo("Ac2dJh9s7c", "QhKs3cTd8d") == r5("AcKsQhJhTd")
    # broadway beats K-high, steel wheel is the lowest straight flush
    assert r5("AcKdQhJsTc") > r5("KcQdJhTs9c")
    assert r5("5h4h3h2hAh") == E._CATEGORY_START[8]


def test_kickers_and_ties():
    assert r5("AcAdKhQsJc") > r5("AhAsKcQdTc") > r5("AcAdKhJsTc")
    assert r5("KcKdQhQsAc") > r5("KhKsQcQdJc")
    assert r5("AcAdKhQsJc") == r5("AhAsKdQcJd")  # same ranks, different suits: tie
    assert r5("2c2d2h3s3c") > r5("AcAdAhKsQc")  # any full house beats any three of a kind
    assert r5("AcKcQcJc9c") > r5("AcKdQhJsTc")  # flush beats straight
    # board pair: AA + 77K two pair beats AA + 79K one pair, and is the PLO value
    assert plo("AhAs3c4d5h", "7c7d2h9sKc") == r5("AhAs7c7dKc")
    # a pocket pair with a board pair makes two pair
    assert plo("QcQd3c4d5h", "7c7d2h9sKc") == r5("QcQd7c7dKc")


def test_plo_broadcast_shapes():
    hole, board = _random_plo(60, 3)
    v = E.plo_value(hole.reshape(3, 4, 5, 5), board.reshape(3, 4, 5, 5))
    assert v.shape == (3, 4, 5) and np.array_equal(v.ravel(), E.plo_value(hole, board))
    one = E.plo_value(hole[0], board)  # one hole vs many boards
    assert one.shape == (60,) and one[0] == E.plo_value(hole[0], board[0])
