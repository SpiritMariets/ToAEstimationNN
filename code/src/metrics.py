"""Evaluate variable-length collections of multipath delays (NumPy/SciPy only).

All delays, ``tolerance`` and ``cutoff`` must use the SAME units. No sorting,
deduplication, clipping, token removal or unit conversion is performed here.
In particular, a physical zero delay is valid; remove SOS/EOS/padding using
sequence metadata before calling this module, not by filtering delay values.

Matching for detection metrics maximizes the number of one-to-one pairs with
absolute error <= tolerance, then minimizes their total squared error. OSPA
uses its own optimal assignment of truncated distances; its cutoff is a
separate parameter from the detection tolerance.

Reference: D. Schuhmacher, B.-T. Vo, B.-N. Vo, "A Consistent Metric for
Performance Evaluation of Multi-Object Filters", IEEE TSP, 2008,
doi:10.1109/TSP.2008.920469.
"""

from dataclasses import asdict, dataclass
from itertools import zip_longest
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def _delays(values: Sequence[float], name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError(f"{name} must contain real numbers")
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values")
    return values


def _parameter(value: float, name: str, minimum: float, inclusive: bool) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(value) or (value < minimum if inclusive else value <= minimum):
        relation = ">=" if inclusive else ">"
        raise ValueError(f"{name} must be finite and {relation} {minimum}")
    return value


def _distances(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    # Overflow of a distance between finite extreme inputs means "too far".
    with np.errstate(over="ignore"):
        return np.abs(truth[:, None] - predicted[None, :])


def _match(truth: np.ndarray, predicted: np.ndarray, tolerance: float):
    if not len(truth) or not len(predicted):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty.copy()
    distances = _distances(truth, predicted)
    if tolerance:
        # Unit conversion/subtraction can move a boundary pair by a few ULPs.
        # Allow roundoff at the scale of the timestamps, not a physical margin.
        scale = np.maximum(np.maximum(np.abs(truth[:, None]),
                                      np.abs(predicted[None, :])), tolerance)
        roundoff = 4 * np.finfo(float).eps * scale
        with np.errstate(over="ignore"):
            valid = distances <= tolerance + roundoff
    else:
        valid = distances == 0
    # A full rectangular assignment has r entries. Valid costs are <= 1,
    # so one invalid edge must cost MORE than any possible sum of valid costs.
    r = min(len(truth), len(predicted))
    costs = np.full(distances.shape, r + 1.0)
    with np.errstate(over="ignore"):
        costs[valid] = np.minimum(distances[valid] / tolerance, 1.0) ** 2 if tolerance else 0.0
    rows, cols = linear_sum_assignment(costs)
    keep = valid[rows, cols]
    return rows[keep], cols[keep]


def match_delays(
    true_delays: Sequence[float],
    predicted_delays: Sequence[float],
    *,
    tolerance: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return matched truth/prediction indices; the tolerance is inclusive.

    Maximize the number of admissible pairs, then minimize squared error.
    Duplicate predictions are separate entries and cannot share a true ray.
    A zero tolerance requests exact equality.
    """
    tolerance = _parameter(tolerance, "tolerance", 0.0, True)
    return _match(_delays(true_delays, "true_delays"),
                  _delays(predicted_delays, "predicted_delays"), tolerance)


def _ospa(truth: np.ndarray, predicted: np.ndarray, cutoff: float, p: float) -> float:
    n = max(len(truth), len(predicted))
    if not n:
        return 0.0
    if not len(truth) or not len(predicted):
        return cutoff
    # Normalize before exponentiation to avoid unit-dependent numerical issues.
    with np.errstate(over="ignore"):
        costs = np.minimum(_distances(truth, predicted) / cutoff, 1.0) ** p
    rows, cols = linear_sum_assignment(costs)
    total = costs[rows, cols].sum() + abs(len(truth) - len(predicted))
    return float(cutoff * (total / n) ** (1.0 / p))


def ospa_distance(
    true_delays: Sequence[float],
    predicted_delays: Sequence[float],
    *,
    cutoff: float,
    p: float = 2.0,
) -> float:
    """OSPA distance, in the input delay units; cutoff > 0 and p >= 1.

    For m <= n, OSPA^p = (min_assignment sum(min(error, cutoff)^p)
    + cutoff^p * (n-m)) / n. Both empty -> 0; one empty -> cutoff.
    """
    cutoff = _parameter(cutoff, "cutoff", 0.0, False)
    p = _parameter(p, "p", 1.0, True)
    return _ospa(_delays(true_delays, "true_delays"),
                 _delays(predicted_delays, "predicted_delays"), cutoff, p)


def _detection_scores(tp: int, n_true: int, n_pred: int):
    if n_true + n_pred == 0:
        return 1.0, 1.0, 1.0
    return (tp / n_pred if n_pred else 0.0,
            tp / n_true if n_true else 0.0,
            2.0 * tp / (n_true + n_pred))


@dataclass(frozen=True)
class DelaySetMetrics:
    ospa: float
    matched_rmse: Optional[float]
    matched_mae: Optional[float]
    precision: float
    recall: float
    f1: float
    true_count: int
    predicted_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    absolute_count_error: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_delay_set(
    true_delays: Sequence[float],
    predicted_delays: Sequence[float],
    *,
    tolerance: float,
    cutoff: float,
    p: float = 2.0,
) -> DelaySetMetrics:
    """Evaluate one channel, including missed and false ray counts.

    RMSE/MAE are conditional on matched rays, and are None when no pairs
    exist. Both sets empty -> precision/recall/F1 = 1; just one empty -> 0.
    Negative and zero delays are accepted (e.g. relative delay coordinates).
    """
    truth = _delays(true_delays, "true_delays")
    predicted = _delays(predicted_delays, "predicted_delays")
    tolerance = _parameter(tolerance, "tolerance", 0.0, True)
    cutoff = _parameter(cutoff, "cutoff", 0.0, False)
    p = _parameter(p, "p", 1.0, True)
    rows, cols = _match(truth, predicted, tolerance)
    errors = np.abs(truth[rows] - predicted[cols])
    tp, n_true, n_pred = len(rows), len(truth), len(predicted)
    precision, recall, f1 = _detection_scores(tp, n_true, n_pred)
    rmse = mae = None
    if tp:
        scale = float(errors.max())
        rmse = float(scale * np.sqrt(np.mean((errors / scale) ** 2))) if scale else 0.0
        mae = float(scale * np.mean(errors / scale)) if scale else 0.0
    return DelaySetMetrics(
        ospa=_ospa(truth, predicted, cutoff, p),
        matched_rmse=rmse, matched_mae=mae,
        precision=precision, recall=recall, f1=f1,
        true_count=n_true, predicted_count=n_pred, true_positives=tp,
        false_positives=n_pred - tp, false_negatives=n_true - tp,
        absolute_count_error=abs(n_pred - n_true),
    )


def evaluate_delay_sets(
    true_sets: Iterable[Sequence[float]],
    predicted_sets: Iterable[Sequence[float]],
    *,
    tolerance: float,
    cutoff: float,
    p: float = 2.0,
    inference_seconds: Optional[Sequence[float]] = None,
) -> dict:
    """Return summary and per-channel metrics for an aligned test collection.

    OSPA mean/std (population std, ddof=0) and count MAE average equally over
    channels. Precision/recall/F1 use pooled counts (micro). Matched RMSE/MAE
    pool matched rays, not per-channel scores. Empty collections are rejected.
    Optional inference times must be one finite, nonnegative duration per
    channel, measured consistently outside this module; reported in ms.
    """
    tolerance = _parameter(tolerance, "tolerance", 0.0, True)
    cutoff = _parameter(cutoff, "cutoff", 0.0, False)
    p = _parameter(p, "p", 1.0, True)
    missing = object()
    results = []
    for index, (truth, pred) in enumerate(zip_longest(true_sets, predicted_sets,
                                                    fillvalue=missing)):
        if truth is missing or pred is missing:
            raise ValueError("true_sets and predicted_sets have different lengths")
        try:
            results.append(evaluate_delay_set(truth, pred, tolerance=tolerance,
                                              cutoff=cutoff, p=p))
        except ValueError as exc:
            raise ValueError(f"channel {index}: {exc}") from exc
    if not results:
        raise ValueError("at least one channel is required")
    tp = sum(r.true_positives for r in results)
    n_true = sum(r.true_count for r in results)
    n_pred = sum(r.predicted_count for r in results)
    precision, recall, f1 = _detection_scores(tp, n_true, n_pred)
    rmse = mae = None
    if tp:
        scale = max(r.matched_rmse for r in results if r.true_positives)
        rmse = float(scale * np.sqrt(sum(
            (r.matched_rmse / scale) ** 2 * (r.true_positives / tp)
            for r in results if r.true_positives))) if scale else 0.0
        mae = float(sum(r.matched_mae * (r.true_positives / tp)
                        for r in results if r.true_positives))
    ospas = np.array([r.ospa for r in results])
    summary = {
        "num_channels": len(results),
        "ospa_mean": float(ospas.mean()),
        "ospa_std": float(ospas.std(ddof=0)),
        "matched_rmse": rmse, "matched_mae": mae,
        "precision": precision, "recall": recall, "f1": f1,
        "count_mae": float(np.mean([r.absolute_count_error for r in results])),
        "count_accuracy": float(np.mean([r.absolute_count_error == 0 for r in results])),
        "true_count": n_true, "predicted_count": n_pred,
        "true_positives": tp,
        "false_positives": n_pred - tp, "false_negatives": n_true - tp,
    }
    if inference_seconds is not None:
        times = _delays(inference_seconds, "inference_seconds")
        if len(times) != len(results) or np.any(times < 0):
            raise ValueError("inference_seconds must have one nonnegative value per channel")
        times = times * 1000.0
        if not np.isfinite(times).all():
            raise ValueError("inference_seconds is too large to express in milliseconds")
        summary.update(inference_ms_mean=float(times.mean()),
                       inference_ms_median=float(np.median(times)),
                       inference_ms_p95=float(np.percentile(times, 95)))
    return {"summary": summary, "per_channel": [r.to_dict() for r in results]}
