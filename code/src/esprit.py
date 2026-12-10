"""Компактный LS-ESPRIT + MDL для равномерного комплексного CFR.

Матрица наблюдений: Z.shape=(N-m+1, m).
MDL использует спектр меньшей ковариации Z^H Z и N-m+1 наблюдений;
ESPRIT — сдвиговую инвариантность левого сигнального подпространства.
Перекрывающиеся окна коррелированы: гарантия MDL для независимых наблюдений
здесь автоматически не применяется. Частоты: f[k] = k*delta_f, delta_f в Гц.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import svd


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} должен быть целым >= {minimum}")
    return int(value)


def estimate_n_sources(eigenvalues, N, M, eps=1e-15):
    """Порядок MDL, включая 0. На вход подаются S**2, а не S.

    eps — относительный численный floor после деления на максимум спектра.
    Его значение следует фиксировать до тестирования; слабые моды могут быть
    чувствительны к этому параметру. N >= M >= 2.
    """
    N, M = _integer(N, "N", 2), _integer(M, "M", 2)
    values = np.asarray(eigenvalues)
    if values.shape != (M,) or np.iscomplexobj(values) or not np.issubdtype(values.dtype, np.number):
        raise ValueError("нужны ровно M вещественных собственных значений")
    values = values.astype(float)
    if N < M or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("требуются N >= M и конечные неотрицательные значения")
    if not np.isscalar(eps) or np.iscomplexobj(eps) or not np.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("eps должен быть конечным числом между 0 и 1")
    if values.max() == 0:
        return 0
    values = np.maximum(np.sort(values / values.max())[::-1], eps)
    scores = np.empty(M)
    for k in range(M):
        noise = values[k:]
        # log(AM/GM) вместо вычисления exp(mean(log(...))) и отношения.
        likelihood = N * (M - k) * max(np.log(noise.mean()) - np.log(noise).mean(), 0.0)
        scores[k] = likelihood + 0.5 * k * (2 * M - k) * np.log(N)
    return int(np.argmin(scores))


def esprit(CFR, delta_f, m=512, eps=1e-15):
    """LS-ESPRIT с MDL; результат — отсортированные задержки в секундах.

    2 <= m <= (len(CFR)+1)//2. Порядок выбирается среди 0..m-1.
    Задержки определяются по модулю 1/delta_f.
    """
    x = np.asarray(CFR)
    if x.ndim != 1 or len(x) < 4 or not np.issubdtype(x.dtype, np.number):
        raise ValueError("CFR должен быть одномерным числовым массивом длины >= 4")
    x = x.astype(np.complex128, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("CFR содержит NaN/Inf")
    if not np.isscalar(delta_f) or np.iscomplexobj(delta_f) or not np.isfinite(delta_f) or delta_f <= 0:
        raise ValueError("delta_f должен быть конечным положительным числом в Гц")
    m = _integer(m, "m", 2)
    k = len(x) - m + 1
    if k < m:
        raise ValueError("требуется 2 <= m <= (len(CFR)+1)//2")
    scale = float(np.max(np.abs(x)))
    if scale == 0:
        # Одновременно проверяем eps и допустимость конфигурации MDL.
        estimate_n_sources(np.zeros(m), k, m, eps)
        return np.empty(0)
    normalized = x / scale
    Z = np.ascontiguousarray(sliding_window_view(normalized, k).T) / np.sqrt(k)
    U, S, _ = svd(Z, full_matrices=False)
    n_sources = estimate_n_sources(S**2, k, m, eps)
    if n_sources == 0:
        return np.empty(0)
    Us1, Us2 = U[:-1, :n_sources], U[1:, :n_sources]
    if np.linalg.matrix_rank(Us1) < n_sources:
        raise np.linalg.LinAlgError("сдвинутое сигнальное подпространство вырождено")
    Psi = np.linalg.lstsq(Us1, Us2, rcond=None)[0]
    poles = np.linalg.eigvals(Psi)
    if not np.isfinite(poles).all() or np.any(np.abs(poles) == 0):
        raise np.linalg.LinAlgError("неопределённая фаза полюсов ESPRIT")
    period = 1.0 / delta_f
    delays = np.mod(-np.angle(poles) / (2 * np.pi * delta_f), period)
    roundoff = 16 * np.finfo(float).eps * period
    delays[(delays <= roundoff) | (period - delays <= roundoff)] = 0.0
    delays.sort()
    return delays
