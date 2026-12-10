import numpy as np
import pytest

from cucurucho.cards import (FULL_DECK, format_card, format_cards, format_flops, parse_card, parse_cards,
                             parse_flops, small_deck)


def test_card_ids():
    assert parse_card("2c") == 0 and parse_card("2s") == 3 and parse_card("Ac") == 48 and parse_card("As") == 51
    assert [format_card(c) for c in range(52)] == [r + s for r in "23456789TJQKA" for s in "cdhs"]
    assert FULL_DECK.tolist() == list(range(52))


def test_roundtrip_and_errors():
    s = "AhKh7c7d2s"
    assert format_cards(parse_cards(s)) == s
    assert parse_cards("Ah Kh, 7c").tolist() == [50, 46, 20]
    f = parse_flops("QhJh4c/9s8s2d")
    assert f.shape == (2, 3) and format_flops(f) == "QhJh4c/9s8s2d"
    for bad in ("AhAh", "Xh", "A", "1c"):
        with pytest.raises(ValueError):
            parse_cards(bad)
    with pytest.raises(ValueError):
        parse_flops("QhJh4c/9s8sQh")


def test_small_deck():
    d = small_deck("89TJQKA", "cdh")
    assert len(d) == 21 and len(set(d.tolist())) == 21
    assert all(c // 4 >= 6 and c % 4 <= 2 for c in d)
    assert np.array_equal(small_deck("23456789TJQKA", "cdhs"), FULL_DECK)
