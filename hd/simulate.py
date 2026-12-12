"""Симулятор спроса на такси (выезды из зоны по часам) для Алматы.

Почему симулятор. Открытых поездок с привязкой к районам Алматы нет (ни такси, ни проката, ни Onay).
Правила курса разрешают синтетические данные. Поэтому город, погода, праздники и статистика районов
настоящие, а поездки рождаются из прозрачной модели. Главное: модель знает «правду», поэтому
тезис проекта можно проверить экспериментом, а не только корреляцией.

Модель (для зоны z, дня d, часа h):

    λ[z,d,h] = Σ_a  rate_a · mass[z,a] · u[z,a] · tmpl_a(h | тип дня, зона) · day_a(d) · weather_a(d,h) · trend(d)
    выезды ~ NegBin(mean = λ · e[z,d], dispersion = r)

  * a — повод поездки: дом, работа, учёба, магазины, еда, ночная жизнь, аэропорт, вокзал, метро, досуг;
  * mass[z,a] — «масса» повода в зоне из OSM (жители, рабочие места, студенты, магазины, бары, ...);
  * u[z,a] — ненаблюдаемая особенность зоны (лог-нормальный шум, фиксирован на зону): то, чего нет в OSM;
  * tmpl_a — форма дня (смесь гауссовых пиков по часам) для будней, субботы, воскресенья/праздника;
  * ЛЮДИ входят в модель двумя ручками:
      gamma — насколько число поездок жителя на такси растёт с зарплатой района: (wage / wage_city)^gamma;
      delta — на сколько часов раньше утренний пик дома в самом бедном районе (ранние смены, базары);
  * e[z,d] — шум «день × зона» (лог-нормальный), r — сверхдисперсия счётчиков.

Все числа-допущения собраны в Params и в таблице data/README.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import holidays
import numpy as np
import pandas as pd

ACTIVITIES = ['home', 'work', 'edu', 'retail', 'food', 'night', 'airport', 'rail', 'metro', 'leisure']

# доля поводов в выездах по городу за обычный будний день (допущение, см. data/README.md)
SHARES = {'home': 0.40, 'work': 0.22, 'edu': 0.05, 'retail': 0.11, 'food': 0.08, 'night': 0.04,
          'airport': 0.03, 'rail': 0.02, 'metro': 0.02, 'leisure': 0.03}


@dataclass
class Params:
    gamma: float = 1.0          # эластичность поездок жителей по зарплате района
    delta: float = 0.75         # сдвиг утреннего пика (часы) в самом бедном районе
    city_trips: float = 150_000  # выездов в обычный будний день по городу
    zone_sigma: float = 0.35    # ненаблюдаемые особенности зоны (лог-нормальный σ)
    day_sigma: float = 0.10     # шум «зона × день»
    city_day_sigma: float = 0.04  # общий шум дня по городу
    nb_r: float = 6.0           # сверхдисперсия (чем меньше, тем шумнее)
    growth: float = 0.08        # рост рынка в год
    seed: int = 7
    shares: dict = field(default_factory=lambda: dict(SHARES))


# ---------------------------------------------------------------- календарь
def kz_holidays(years) -> dict:
    h = holidays.country_holidays('KZ', years=years, language='en_US')
    return {pd.Timestamp(d): name for d, name in sorted(h.items())}


def build_calendar(weather: dict) -> tuple[pd.DataFrame, dict]:
    """Таблица дней + погода по часам [D, 24]. weather — ответ Open-Meteo."""
    d = pd.DataFrame(weather['daily'])
    d['date'] = pd.to_datetime(d.pop('time'))
    hol = kz_holidays(sorted(d.date.dt.year.unique()))
    d['dow'] = d.date.dt.day_of_week
    d['holiday'] = d.date.map(hol).fillna('')
    d['is_holiday'] = d.holiday != ''
    d['daytype'] = np.where(d.is_holiday | (d.dow == 6), 'sunday', np.where(d.dow == 5, 'saturday', 'weekday'))
    # канун выходного/праздника: вечером больше ночной жизни, а ночь (0–4 ч) следующего дня — продолжение
    nxt_off = np.r_[d.daytype.values[1:] != 'weekday', True]
    d['eve_off'] = nxt_off
    d['prev_eve_off'] = np.r_[False, nxt_off[:-1]]
    hourly = pd.DataFrame(weather['hourly'])
    n = len(d)
    wx = {k: hourly[k].to_numpy(dtype=float)[: n * 24].reshape(n, 24) for k in ('temperature_2m', 'precipitation', 'snowfall')}
    for k in wx:
        wx[k] = np.nan_to_num(wx[k])
    return d, wx


# ---------------------------------------------------------------- формы дня
H = np.arange(24)


def bumps(*peaks, base=0.02) -> np.ndarray:
    """Смесь гауссовых пиков по кругу суток: peaks = (час, ширина, вес). Нормировано на 1."""
    y = np.full(24, base, dtype=float)
    for c, w, a in peaks:
        dist = np.minimum(np.abs(H - c), 24 - np.abs(H - c))
        y += a * np.exp(-0.5 * (dist / w) ** 2)
    return y / y.sum()


def templates() -> dict:
    """tmpl[a][daytype] — форма дня (24 доли) и мультипликатор объёма дня относительно будней."""
    t = {
        'work': {'weekday': (bumps((18, 1.2, 1.0), (13, 1.5, 0.3), (9.5, 1, 0.12)), 1.0),
                 'saturday': (bumps((15, 3, 1.0)), 0.35), 'sunday': (bumps((15, 3, 1.0)), 0.18)},
        'edu': {'weekday': (bumps((14, 1.5, 0.8), (17, 1.5, 0.6), (11, 1, 0.2)), 1.0),
                'saturday': (bumps((13, 2, 1.0)), 0.30), 'sunday': (bumps((14, 3, 1.0)), 0.05)},
        'retail': {'weekday': (bumps((13, 3, 0.6), (19, 2, 1.0)), 1.0),
                   'saturday': (bumps((15, 3, 1.0)), 1.5), 'sunday': (bumps((15, 3, 1.0)), 1.4)},
        'food': {'weekday': (bumps((13, 1.5, 0.5), (21, 2, 1.0)), 1.0),
                 'saturday': (bumps((14, 2, 0.5), (21.5, 2.2, 1.0)), 1.3), 'sunday': (bumps((14, 2, 0.7), (20, 2, 1.0)), 1.2)},
        'airport': {k: (bumps((2, 1.8, 1.0), (6, 1.5, 0.8), (13, 4, 0.6), (20, 3, 0.7), base=0.3), 1.0)
                    for k in ('weekday', 'saturday', 'sunday')},
        'rail': {k: (bumps((7, 1.2, 1.0), (19, 2, 0.8), (23, 1.2, 0.4)), 1.0) for k in ('weekday', 'saturday', 'sunday')},
        'metro': {'weekday': (bumps((19, 1.5, 1.0), (9, 1.2, 0.4)), 1.0),
                  'saturday': (bumps((16, 3, 1.0)), 0.6), 'sunday': (bumps((16, 3, 1.0)), 0.5)},
        'leisure': {'weekday': (bumps((18, 3, 1.0)), 1.0),
                    'saturday': (bumps((14, 3, 1.0)), 2.5), 'sunday': (bumps((14, 3, 1.0)), 2.7)},
    }
    return t


def home_template(daytype: str, shift: np.ndarray) -> tuple[np.ndarray, float]:
    """Выезды из дома: утренний пик сдвигается на shift часов раньше (по зонам). Возвращает [Z, 24]."""
    out = []
    for s in shift:
        if daytype == 'weekday':
            out.append(bumps((8.0 - s, 1.0, 1.0), (13, 3, 0.25), (20, 2, 0.25)))
        elif daytype == 'saturday':
            out.append(bumps((11 - s / 2, 2.5, 1.0), (19, 3, 0.5)))
        else:
            out.append(bumps((12, 3, 1.0), (18, 3, 0.5)))
    mult = {'weekday': 1.0, 'saturday': 0.75, 'sunday': 0.65}[daytype]
    return np.array(out), mult


def night_template(eve_off: bool, prev_eve_off: bool) -> tuple[np.ndarray, float]:
    """Ночная жизнь: вечер (20–23) зависит от того, выходной ли завтра, ночь (0–4) — был ли выходным вечер."""
    y = np.zeros(24)
    y[20:24] = np.array([0.3, 0.6, 1.0, 1.2]) * (1.0 if eve_off else 0.35)
    y[0:5] = np.array([1.3, 1.1, 0.8, 0.5, 0.25]) * (1.0 if prev_eve_off else 0.3)
    y[17:20] = [0.1, 0.15, 0.2]
    total = y.sum()
    return y / total, total / 2.6  # 2.6 — сумма в обычный будний день → множитель объёма


# ---------------------------------------------------------------- массы поводов
def activity_masses(z: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """mass[z, a] из признаков зоны. Масштаб не важен: потом всё калибруется на доли SHARES."""
    wage_rel = z.wage / np.average(z.wage, weights=z.population.clip(lower=1))
    m = pd.DataFrame(index=z.index)
    m['home'] = z.population * wage_rel ** gamma
    m['work'] = (30 * z.n_office + 4 * z.n_shop + 6 * z.n_food + 150 * z.n_edu + 60 * z.n_health + 20 * z.n_hotel
                 + 80 * z.n_market + 150 * z.n_industrial + 100 * z.n_commercial_area + 30 * z.n_school
                 + z.commercial_floor_m2 / 40)
    m['edu'] = 1500 * z.n_edu
    m['retail'] = z.n_shop + 25 * z.n_mall + 15 * z.n_market
    m['food'] = z.n_food.astype(float)
    m['night'] = z.n_night + 0.15 * z.n_food + 0.3 * z.n_hotel
    m['airport'] = (z.n_airport > 0).astype(float)
    m['rail'] = z.n_rail.astype(float)
    m['metro'] = z.n_metro.astype(float)
    m['leisure'] = z.n_park + z.n_culture + 2 * z.n_sport
    return m[ACTIVITIES].astype(float)


def season(a: str, month: np.ndarray) -> np.ndarray:
    """Сезонность по месяцам для повода a."""
    m = np.asarray(month)
    summer = np.isin(m, [6, 7, 8])
    winter = np.isin(m, [12, 1, 2])
    f = np.ones(len(m))
    if a == 'edu':
        f[np.isin(m, [7, 8])] = 0.25
        f[m == 6] = 0.6
        f[m == 1] = 0.7
    elif a == 'leisure':
        f[summer] = 1.6
        f[winter] = 0.6
    elif a in ('night', 'food'):
        f[summer] = 1.15
    elif a == 'work':
        f[m == 8] = 0.9
    elif a == 'airport':
        f[summer] = 1.25
    f[winter] *= 1.08  # зимой на такси ездят чаще
    return f


def weather_factor(a: str, wx: dict) -> np.ndarray:
    """[D, 24]: дождь и снег прибавляют поездки по делам, сильный снегопад срезает досуг."""
    rain = (wx['precipitation'] > 0.3) & (wx['snowfall'] <= 0)
    snow = wx['snowfall']
    cold = wx['temperature_2m'] < -12
    f = np.ones_like(snow)
    if a in ('home', 'work', 'edu', 'metro', 'rail'):
        f = f * np.where(rain, 1.15, 1.0) * np.where(snow > 0.2, 1.25, 1.0) * np.where(cold, 1.1, 1.0)
    elif a in ('leisure', 'retail', 'food', 'night'):
        f = f * np.where(rain, 0.9, 1.0) * np.where(snow > 0.2, 0.75, 1.0) * np.where(cold, 0.85, 1.0)
    # снегопад сильнее 1 см/ч: город встаёт, часть поездок отменяется
    return f * np.where(snow > 1.0, 0.7, 1.0)


def holiday_factor(a: str, cal: pd.DataFrame) -> np.ndarray:
    """[D, 24]: особые дни — Новый год, Наурыз и т. п."""
    f = np.ones((len(cal), 24))
    for i, (date, name) in enumerate(zip(cal.date, cal.holiday)):
        name = name if isinstance(name, str) else ''  # из CSV пустая строка читается как NaN
        if date.month == 1 and date.day == 1:
            f[i, 0:5] = {'night': 4.0, 'food': 2.5, 'home': 1.5}.get(a, 1.0)
            f[i, 5:15] *= 0.6
        if date.month == 12 and date.day == 31:
            f[i, 14:20] *= {'retail': 1.6, 'food': 1.3}.get(a, 1.0)
            f[i, 20:24] *= {'home': 0.6, 'work': 0.5}.get(a, 1.0)
        if 'Nowruz' in name and a == 'leisure':
            f[i] *= 2.0
        if name and a == 'airport':
            f[i] *= 1.2
    return f


# ---------------------------------------------------------------- симуляция
def calibrate_rates(mass: pd.DataFrame, p: Params) -> dict:
    """rate_a так, чтобы в обычный будний день повод a давал свою долю city_trips."""
    return {a: p.shares[a] * p.city_trips / max(mass[a].sum(), 1e-9) for a in ACTIVITIES}


def expected_day(z: pd.DataFrame, p: Params, daytype: str, eve_off=False, prev_eve_off=False,
                 mass: pd.DataFrame | None = None, u: pd.DataFrame | None = None) -> np.ndarray:
    """Ожидаемые выезды [Z, 24] в типичный день без погоды, праздников, роста и шума."""
    mass = activity_masses(z, p.gamma) if mass is None else mass
    u = zone_effects(z, p) if u is None else u
    rates = calibrate_rates(mass, p)
    tm = templates()
    wage = z.wage.to_numpy(dtype=float)
    poor = (wage.max() - wage) / (wage.max() - wage.min())  # 1 — самый бедный район, 0 — самый богатый
    lam = np.zeros((len(z), 24))
    for a in ACTIVITIES:
        if a == 'home':
            shape, mult = home_template(daytype, p.delta * poor)
        elif a == 'night':
            sh, mult = night_template(eve_off, prev_eve_off)
            shape = np.broadcast_to(sh, (len(z), 24))
        else:
            sh, mult = tm[a][daytype]
            shape = np.broadcast_to(sh, (len(z), 24))
        lam += (rates[a] * mass[a].to_numpy() * u[a].to_numpy() * mult)[:, None] * shape
    return lam


def zone_effects(z: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Ненаблюдаемые особенности зоны u[z, a]: лог-нормальный множитель со средним 1."""
    rng = np.random.default_rng(p.seed + 1000)
    s = p.zone_sigma
    return pd.DataFrame(np.exp(rng.normal(-s ** 2 / 2, s, size=(len(z), len(ACTIVITIES)))), index=z.index, columns=ACTIVITIES)


def simulate(z: pd.DataFrame, cal: pd.DataFrame, wx: dict, p: Params, mass: pd.DataFrame | None = None,
             u: pd.DataFrame | None = None, intervention=None, return_mean: bool = False):
    """Выезды [Z, D, 24] (int32). intervention(a, lam_zdh, cal) -> lam_zdh — сценарий Stage 4.

    return_mean=True дополнительно возвращает ожидаемое значение mu [Z, D, 24] (до шума счётчиков):
    это «идеальный прогноз», по нему в Stage 3 отделяется неустранимая ошибка от ошибки модели.
    """
    rng = np.random.default_rng(p.seed)
    mass = activity_masses(z, p.gamma) if mass is None else mass
    u = zone_effects(z, p) if u is None else u
    rates = calibrate_rates(mass, p)
    tm = templates()
    wage = z.wage.to_numpy(dtype=float)
    poor = (wage.max() - wage) / (wage.max() - wage.min())
    Z, D = len(z), len(cal)
    years = (cal.date - cal.date.iloc[0]).dt.days.to_numpy() / 365.25
    trend = (1 + p.growth) ** years
    month = cal.date.dt.month.to_numpy()
    home_shapes = {dt: home_template(dt, p.delta * poor) for dt in ('weekday', 'saturday', 'sunday')}

    lam = np.zeros((Z, D, 24))
    for a in ACTIVITIES:
        base = rates[a] * mass[a].to_numpy() * u[a].to_numpy()  # [Z]
        if a == 'home':
            shape = np.stack([home_shapes[dt][0] for dt in cal.daytype], axis=1)  # [Z, D, 24]
            mult = np.array([home_shapes[dt][1] for dt in cal.daytype])
        elif a == 'night':
            sh = [night_template(e, pe) for e, pe in zip(cal.eve_off, cal.prev_eve_off)]
            shape = np.stack([s for s, _ in sh])[None]  # [1, D, 24]
            mult = np.array([m for _, m in sh])
        else:
            shape = np.stack([tm[a][dt][0] for dt in cal.daytype])[None]
            mult = np.array([tm[a][dt][1] for dt in cal.daytype])
        day = mult * season(a, month) * trend  # [D]
        mod = weather_factor(a, wx) * holiday_factor(a, cal)  # [D, 24]
        part = base[:, None, None] * shape * (day[:, None] * mod)[None]
        if intervention is not None:
            part = intervention(a, part, cal)
        lam += part

    city = np.exp(rng.normal(0, p.city_day_sigma, size=D))
    zd = np.exp(rng.normal(-p.day_sigma ** 2 / 2, p.day_sigma, size=(Z, D)))
    mu = lam * (city[None, :] * zd)[:, :, None]
    # NegBin через гамма-пуассоновскую смесь
    g = rng.gamma(p.nb_r, mu / p.nb_r)
    counts = rng.poisson(g).astype(np.int32)
    return (counts, mu.astype(np.float32)) if return_mean else counts


def params_dict(p: Params) -> dict:
    return asdict(p)
