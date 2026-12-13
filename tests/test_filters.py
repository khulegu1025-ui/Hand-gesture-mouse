import numpy as np

from gesture.filters import OneEuro, OneEuro2D

DT = 1 / 30


def run(filt, values, dt=DT):
    return [filt(v, i * dt) for i, v in enumerate(values)]


def test_first_sample_passes_through():
    f = OneEuro(1.2, 0.02)
    assert f(123.0, 0.0) == 123.0


def test_constant_input_stays_constant():
    out = run(OneEuro(1.2, 0.02), [500.0] * 50)
    assert all(abs(v - 500.0) < 1e-9 for v in out)


def test_jitter_at_rest_is_reduced_at_least_2_5x():
    rng = np.random.default_rng(3)
    noisy = 500 + rng.normal(0, 1.0, 400)
    out = np.array(run(OneEuro(1.2, 0.02), noisy))
    assert noisy[50:].std() / out[50:].std() >= 2.5


def test_fast_motion_has_small_lag():
    ramp = np.arange(80) * 33.0                      # about 1000 px per second
    out = np.array(run(OneEuro(1.2, 0.02), ramp))
    lag_in_samples = (ramp[40:] - out[40:]) / 33.0
    assert lag_in_samples.mean() < 2.0


def test_reset_makes_next_sample_pass_through():
    f = OneEuro(1.2, 0.02)
    run(f, [0.0] * 10)
    f.reset()
    assert f(900.0, 5.0) == 900.0


def test_non_increasing_time_does_not_break():
    f = OneEuro(1.2, 0.02)
    f(10.0, 1.0)
    y = f(20.0, 1.0)             # same timestamp
    assert np.isfinite(y)
    assert np.isfinite(f(30.0, 0.5))   # time went backwards


def test_two_dimensional_filter_filters_each_axis():
    f = OneEuro2D(1.2, 0.02)
    assert f((10.0, 20.0), 0.0) == (10.0, 20.0)
    x, y = f((10.0, 20.0), DT)
    assert (x, y) == (10.0, 20.0)
