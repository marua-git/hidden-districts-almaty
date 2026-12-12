"""Метрики, которые нужны в нескольких ноутбуках и в тестах."""
from __future__ import annotations

import numpy as np

SEEDS = [7, 11, 23, 42, 101]  # «≥ 5 запусков» из правил курса


def shares(x: np.ndarray, axis=-1) -> np.ndarray:
    """Нормирует на сумму 1 вдоль оси (нулевые строки остаются нулями)."""
    s = x.sum(axis=axis, keepdims=True)
    return np.divide(x, s, out=np.zeros_like(x, dtype=float), where=s > 0)


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index между двумя распределениями по одним и тем же корзинам.

    expected, actual — счётчики или доли по корзинам (здесь — 24 часа суток).
    PSI = Σ (a − e) · ln(a / e). Учебные пороги: 0,1 — внимание, 0,25 — тревога.
    """
    e = np.clip(shares(np.asarray(expected, dtype=float)), eps, None)
    a = np.clip(shares(np.asarray(actual, dtype=float)), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def ks_hours(expected_counts: np.ndarray, actual_counts: np.ndarray) -> float:
    """Статистика KS (максимальная разница накопленных долей) для распределения выездов по часам."""
    e = np.cumsum(shares(np.asarray(expected_counts, dtype=float)))
    a = np.cumsum(shares(np.asarray(actual_counts, dtype=float)))
    return float(np.max(np.abs(e - a)))


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error: Σ|y − ŷ| / Σy."""
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), 1e-9))


def bias(y: np.ndarray, yhat: np.ndarray) -> float:
    """Смещение прогноза: (Σŷ − Σy) / Σy. Плюс — модель завышает спрос."""
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    return float((yhat.sum() - y.sum()) / max(y.sum(), 1e-9))


def ci95(samples) -> dict:
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    return {'медиана': float(np.median(s)), '2.5%': float(np.percentile(s, 2.5)), '97.5%': float(np.percentile(s, 97.5))}


def mean_std(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {'mean': float(v.mean()), 'std': float(v.std(ddof=1)) if len(v) > 1 else 0.0, 'runs': [float(x) for x in v]}


def mmd_rbf(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Maximum Mean Discrepancy с гауссовым ядром (несмещённая оценка). 0 — наборы неотличимы.

    gamma по умолчанию — правило медианы на объединённых данных.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xy = np.vstack([x, y])
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    if gamma is None:
        gamma = 1.0 / np.median(d2[d2 > 0])
    k = np.exp(-gamma * d2)
    n, m = len(x), len(y)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
