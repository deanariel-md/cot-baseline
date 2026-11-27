import io

import pytest

from cot_baseline import correct_panel, corrected_gain, count_tokens, is_long, long_share, share_reordered
from cot_baseline.cli import main


def test_is_long_uses_strictly_greater():
    assert not is_long(16)
    assert is_long(17)
    assert is_long(65, cutoff=64) and not is_long(64, cutoff=64)


def test_long_share():
    assert long_share([3, 16, 17, 200]) == 0.5
    with pytest.raises(ValueError):
        long_share([])
    with pytest.raises(ValueError):
        long_share([-1])


def test_corrected_gain():
    assert corrected_gain(16.0, 0.79) == pytest.approx(16.0 * 0.21)
    assert corrected_gain(10.0, 0.0) == 10.0
    assert corrected_gain(10.0, 1.0) == 0.0
    with pytest.raises(ValueError):
        corrected_gain(10.0, 1.2)


def test_correct_panel_ranks():
    rows = [{"model": "a", "forced_gain": 20, "w": 0.9},
            {"model": "b", "forced_gain": 10, "w": 0.0},
            {"model": "c", "forced_gain": 5, "w": 0.0}]
    res = {r["model"]: r for r in correct_panel(rows)}
    assert res["b"]["rank"] == 1 and res["c"]["rank"] == 2 and res["a"]["rank"] == 3
    assert res["a"]["corrected_gain"] == pytest.approx(2.0)
    with pytest.raises(KeyError):
        correct_panel([{"model": "a", "w": 0.1}])


def test_share_reordered():
    forced = {"a": 20, "b": 10, "c": 5}
    requested = {"a": 2, "b": 10, "c": 5}
    assert share_reordered(forced, requested) == pytest.approx(2 / 3)
    assert share_reordered(forced, forced) == 0.0
    with pytest.raises(ValueError):
        share_reordered({"a": 1, "b": 1}, {"a": 1, "b": 2})


def test_count_tokens_forms():
    class HF:
        def encode(self, text, add_special_tokens=True):
            return text.split() + (["<s>"] if add_special_tokens else [])

    assert count_tokens(["a b c", "d"], HF()) == [3, 1]
    assert count_tokens(["a b c"], lambda t: t.split()) == [3]
    assert count_tokens(["a b c"], lambda t: 7) == [7]


def test_cli_w_and_correct(tmp_path):
    ans = tmp_path / "lengths.csv"
    ans.write_text("model,n_tokens\nm1,3\nm1,40\nm2,5\nm2,6\n")
    out = io.StringIO()
    main(["w", str(ans)], out=out)
    assert out.getvalue().splitlines() == ["model,n_answers,w", "m1,2,0.5000", "m2,2,0.0000"]

    gains = tmp_path / "gains.csv"
    gains.write_text("model,forced_gain,w\nm1,20,0.5\nm2,12,0.0\n")
    out = io.StringIO()
    main(["correct", str(gains)], out=out)
    lines = out.getvalue().splitlines()
    assert lines[0] == "model,forced_gain,w,corrected_gain,rank"
    assert lines[1].startswith("m2,12,0.0,12.0000,1")
    assert lines[2].startswith("m1,20,0.5,10.0000,2")
