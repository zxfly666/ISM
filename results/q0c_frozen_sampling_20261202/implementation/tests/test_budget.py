"""Exercise the fixed choice gate without starting CUDA or generating samples."""

from q0c.config import load_config
from q0c.runner import choose_count


def gate(seconds_by_arm):
    cfg = load_config()
    measurements = {
        "arms": {name: {"conservative_seconds_per_sample": duration}
                 for name, duration in zip(cfg["arms"], seconds_by_arm, strict=True)},
        "analysis_seconds": 30,
    }
    return choose_count(cfg, {"started_unix": 0}, measurements, now=30)


def test_128_priority_and_compute_ceiling():
    decision = gate([1, 4, 2, 8])
    assert decision["sample_count_per_arm"] == 128
    assert decision["predicted_seconds_by_count"]["128"]["maximum_network_forwards"] == 122880
    assert decision["predicted_seconds_by_count"]["64"]["fits"]


def test_64_applies_only_if_128_does_not_fit():
    decision = gate([2, 10, 4, 20])
    assert not decision["predicted_seconds_by_count"]["128"]["fits"]
    assert decision["sample_count_per_arm"] == 64


def test_infeasible_stops_without_unapproved_sample_count():
    decision = gate([5, 24, 10, 48])
    assert not decision["feasible"]
    assert decision["sample_count_per_arm"] is None
