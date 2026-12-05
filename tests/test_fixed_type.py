"""The H10-H13 statistics and decision rules (replication_fixed_type), on small hand-made inputs."""
import numpy as np

from mindreader.experiments.replication_fixed_type import history_thirds, verdicts


def _window(units, start_value=0.0):
    """units: (name, history, test_diff): `history` pre-test decisions, then one test decision whose fixed-type loss
    exceeds the static loss by test_diff."""
    names = sorted({u[0] for u in units})
    idx, pre, test, static, fixed = [], [], [], [], []
    for name, history, d in units:
        i = names.index(name)
        for _ in range(history):
            idx.append(i), pre.append(True), test.append(False), static.append(0.7), fixed.append(0.6)
        idx.append(i), pre.append(False), test.append(True), static.append(0.5 + start_value), fixed.append(0.5 + start_value + d)
    idx = np.array(idx)
    return {"names": names, "player_idx": idx, "pre": np.array(pre), "test": np.array(test),
            "player": np.asarray(names, dtype=object)[idx],
            "ll": {"static": np.array(static), "fixed_type": np.array(fixed)}}


def test_history_thirds_cuts_units_and_keeps_players_together():
    # six player-windows with histories 1..6; player a appears in both windows (histories 1 and 6)
    w1 = _window([("a", 1, -0.3), ("b", 2, -0.1), ("c", 3, 0.05)])
    w2 = _window([("a", 6, -0.1), ("d", 4, 0.2), ("e", 5, 0.1)])
    h = history_thirds([w1, w2], "fixed_type", seed=1, n_boot=500)
    assert [r["units"] for r in h["thirds"]] == [2, 2, 2]
    assert [r["history_min"] for r in h["thirds"]] == [1, 3, 5]
    assert np.allclose([r["pooling"] for r in h["thirds"]], [-0.2, 0.125, 0.0])
    assert np.isclose(h["longest_minus_shortest"], 0.2)
    assert h["players"] == 5 and h["units"] == 6
    lo, hi = h["ci95"]
    assert lo <= hi


def _s(h10, h11, h12, h13):
    return {"H10": {"mean_diff": h10[0], "ci95": list(h10[1])}, "H11": {"ratio": h11[0], "ci95": list(h11[1])},
            "H12": {"mean_diff": h12[0], "ci95": list(h12[1])},
            "H13": {"longest_minus_shortest": h13[0], "ci95": list(h13[1])}}


GOOD = dict(h10=(-0.005, (-0.008, -0.002)), h11=(0.8, (0.6, 0.95)), h12=(-0.001, (-0.002, -0.0005)),
            h13=(0.004, (0.001, 0.007)))


def test_verdicts_follow_the_plan():
    assert verdicts(_s(**GOOD)) == {"H10": "supported", "H11": "supported", "H12": "supported", "H13": "supported"}
    # a significant gain below the 0.002 threshold: H10 not supported, but the gate is open
    v = verdicts(_s(**{**GOOD, "h10": (-0.001, (-0.0015, -0.0005))}))
    assert v["H10"] == "not supported" and v["H11"] == "supported"
    # no significant gain: the others are not evaluable
    v = verdicts(_s(**{**GOOD, "h10": (-0.001, (-0.003, 0.001))}))
    assert v == {"H10": "not supported", "H11": "not evaluable", "H12": "not evaluable", "H13": "not evaluable"}
    v = verdicts(_s(**{**GOOD, "h10": (0.003, (0.001, 0.005))}))
    assert v["H10"] == "opposite direction" and v["H13"] == "not evaluable"
    # H11 needs both the point estimate and the lower bound; opposite when the upper bound is below one half
    assert verdicts(_s(**{**GOOD, "h11": (0.7, (0.55, 0.9))}))["H11"] == "not supported"
    assert verdicts(_s(**{**GOOD, "h11": (0.8, (0.45, 0.95))}))["H11"] == "not supported"
    assert verdicts(_s(**{**GOOD, "h11": (0.3, (0.1, 0.45))}))["H11"] == "opposite direction"
    assert verdicts(_s(**{**GOOD, "h12": (0.001, (0.0002, 0.002))}))["H12"] == "opposite direction"
    assert verdicts(_s(**{**GOOD, "h12": (-0.001, (-0.002, 0.0001))}))["H12"] == "not supported"
    assert verdicts(_s(**{**GOOD, "h13": (-0.004, (-0.007, -0.001))}))["H13"] == "opposite direction"
    assert verdicts(_s(**{**GOOD, "h13": (0.004, (-0.001, 0.007))}))["H13"] == "not supported"


def test_too_few_players_means_nothing_is_evaluable():
    assert set(verdicts(None).values()) == {"not evaluable"}
