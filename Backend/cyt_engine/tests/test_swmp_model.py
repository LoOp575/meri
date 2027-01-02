"""Tests for SWMP market stress tensor and rolling calibration."""
from Backend.swmp_model import calculate_market_stress, rolling_zscore


def test_market_stress_detects_buy_pressure_and_commutator():
    result = calculate_market_stress(
        previous_bid_volume=10, previous_ask_volume=10,
        bid_volume=12, ask_volume=8, market_buy=3, market_sell=1,
        previous_mid=100, mid=101, previous_imbalance=0.0,
        previous_return=0.0,
    )
    assert result["sigmaXX"] > result["sigmaYY"]
    assert result["stress"] > 0
    assert result["tauMax"] >= abs(result["tauXY"])
    assert result["priceReturn"] == 0.01
    assert result["commutator"] == 0.0


def test_cancellation_estimate_subtracts_aggressive_trades():
    result = calculate_market_stress(
        previous_bid_volume=20, previous_ask_volume=20,
        bid_volume=15, ask_volume=17, market_buy=1, market_sell=2,
        previous_mid=100, mid=100,
    )
    assert result["cancelBid"] == 3
    assert result["cancelAsk"] == 2


def test_rolling_zscore_waits_for_full_window_and_handles_zero_variance():
    assert rolling_zscore(4, [1, 2, 3], minimum=4) is None
    assert rolling_zscore(4, [2, 2, 2], minimum=3) == 0.0


def test_rolling_zscore_uses_prior_window():
    score = rolling_zscore(5, [1, 2, 3, 4], minimum=4)
    assert score is not None and score > 2


from Backend.swmp_model import temporal_contraction, directional_persistence


def test_temporal_contraction_weights_newest_sample_more_heavily():
    result = temporal_contraction([10, 0, 0], ticks=3, alpha=0.5)
    assert 0 < result < 10


def test_directional_persistence_requires_full_window_and_counts_neutral():
    assert directional_persistence([1] * 9, ticks=10) == 0.0
    assert directional_persistence([1] * 7 + [-1] * 2 + [0], ticks=10) == 0.5
    assert directional_persistence([1] * 7 + [-1] * 3, ticks=10) == 0.4
    assert directional_persistence([1] * 8 + [-1] * 2, ticks=10) == 0.6
    assert directional_persistence([1] * 7 + [-1] + [1] * 2, ticks=10) == 0.8
