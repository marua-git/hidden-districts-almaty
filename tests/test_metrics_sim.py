"""Проверки метрик дрейфа/ошибки и симулятора (без данных: на маленьком искусственном городе)."""
import numpy as np
import pandas as pd

from hd import simulate as S
from hd.metrics import bias, ks_hours, mmd_rbf, psi, wape


def test_psi_zero_for_same_distribution_and_grows_with_shift():
    e = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1] * 2 + [1] * 6, dtype=float)
    assert psi(e, e) < 1e-9
    shifted = np.roll(e, 1)
    assert psi(e, shifted) > psi(e, 0.5 * e + 0.5 * shifted) > 0


def test_ks_hours_bounds():
    a = np.ones(24)
    b = np.r_[np.ones(12) * 2, np.zeros(12)]
    assert ks_hours(a, a) == 0
    assert abs(ks_hours(a, b) - 0.5) < 1e-9


def test_wape_and_bias():
    y = np.array([10, 0, 5])
    assert wape(y, y) == 0
    assert abs(wape(y, np.array([12, 1, 5])) - 3 / 15) < 1e-9
    assert abs(bias(y, np.array([12, 1, 5])) - 3 / 15) < 1e-9


def test_mmd_same_vs_different():
    r = np.random.default_rng(0)
    x, y = r.normal(size=(200, 4)), r.normal(size=(200, 4))
    z = r.normal(loc=2.0, size=(200, 4))
    assert abs(mmd_rbf(x, y)) < 0.02 < mmd_rbf(x, z)


def _toy_city():
    z = pd.DataFrame({'wage': [300_000, 550_000, 450_000], 'population': [5000, 4000, 0],
                      'area_km2': [0.88] * 3}, index=['a', 'b', 'c'])
    for c in ['n_office', 'n_shop', 'n_food', 'n_edu', 'n_health', 'n_hotel', 'n_market', 'n_industrial', 'n_commercial_area',
              'n_school', 'n_mall', 'n_night', 'n_airport', 'n_rail', 'n_metro', 'n_park', 'n_culture', 'n_sport']:
        z[c] = 0
    z.loc['c', ['n_office', 'n_food', 'n_night']] = [10, 20, 5]
    z['commercial_floor_m2'] = [0, 0, 5000]
    days = pd.date_range('2025-03-03', periods=14)
    weather = {'daily': {'time': days.strftime('%Y-%m-%d').tolist(), 'temperature_2m_mean': [5.0] * 14,
                         'precipitation_sum': [0.0] * 14, 'snowfall_sum': [0.0] * 14},
               'hourly': {'temperature_2m': [5.0] * 336, 'precipitation': [0.0] * 336, 'snowfall': [0.0] * 336}}
    cal, wx = S.build_calendar(weather)
    return z, cal, wx


def test_simulator_is_reproducible_and_shapes_make_sense():
    z, cal, wx = _toy_city()
    p = S.Params(city_trips=5000, seed=3)
    a = S.simulate(z, cal, wx, p)
    b = S.simulate(z, cal, wx, p)
    assert a.shape == (3, 14, 24) and (a == b).all() and (a >= 0).all()
    wd = (cal.daytype == 'weekday').to_numpy()
    home_peak = a[0][wd].sum(0).argmax()
    work_peak = a[2][wd].sum(0).argmax()
    assert 6 <= home_peak <= 9      # жилая зона: утренний пик
    assert 17 <= work_peak <= 23    # офисы и кафе: вечер


def test_delta_moves_morning_peak_earlier_in_poor_zone():
    z, cal, wx = _toy_city()
    late = S.expected_day(z, S.Params(delta=0.0), 'weekday')[0]
    early = S.expected_day(z, S.Params(delta=2.0), 'weekday')[0]
    assert early.argmax() < late.argmax()
