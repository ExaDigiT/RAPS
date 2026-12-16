import pytest

from raps.weather import wet_bulb_stull


# Expected values come from solving the psychrometric equation directly (Magnus saturation pressure,
# 101.325 kPa). Stull's fit is within ~0.2 K at 20-30 degC and up to ~0.7 K low on freezing days.
@pytest.mark.parametrize("t, rh, expected", [
    (20.0, 50.0, 13.88),
    (30.0, 80.0, 27.13),
    (35.0, 30.0, 21.73),
    (0.0, 50.0, -2.85),
    (-8.0, 60.0, -9.48),
])
def test_wet_bulb_matches_reference(t, rh, expected):
    assert wet_bulb_stull(t, rh) == pytest.approx(expected, abs=0.8)


def test_wet_bulb_never_exceeds_air_temperature():
    for t in (-15, 0, 15, 35):
        for rh in (5, 40, 80, 100, 120):
            assert wet_bulb_stull(t, rh) <= t + 1e-9


def test_saturated_air_wet_bulb_equals_air_temperature():
    assert wet_bulb_stull(25.0, 100.0) == pytest.approx(25.0, abs=0.5)
