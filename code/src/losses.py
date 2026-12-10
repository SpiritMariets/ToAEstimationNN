"""Функции потерь для последовательности задержек и оценки SNR."""
import math
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class DelayCollate:
    """Принимает сырые элементы ChannelsDataset, один раз добавляет SOS/EOS."""
    threshold: float = 0.95
    max_len: int = 50

    def __call__(self, items):
        if not items:
            raise ValueError('пустой batch')
        seqs, cirs, counts = [], [], []
        for item in items:
            d = torch.as_tensor(item['delays'], dtype=torch.float32).reshape(-1)
            x = torch.as_tensor(item['cir'], dtype=torch.float32)
            if x.ndim != 2 or x.shape[0] != 2 or not torch.isfinite(x).all():
                raise ValueError('нужен конечный CIR [2,N]')
            if not torch.isfinite(d).all() or torch.any(d < 0) or torch.any(d >= self.threshold):
                raise ValueError('нормированные физические задержки должны быть >=0 и < threshold; '
                                 'иначе predict примет задержку за EOS')
            if torch.any(d[1:] < d[:-1]):
                raise ValueError('ChannelsDataset должен возвращать отсортированные задержки')
            if d.numel() + 1 > self.max_len:
                raise ValueError('увеличьте max-len: нужны шаги для всех задержек и EOS')
            seqs.append(torch.cat((d.new_tensor([0.]), d, d.new_tensor([1.]))))
            counts.append(d.numel())
            cirs.append(x)
        batch = dict(cir=torch.stack(cirs),
                     delays=pad_sequence(seqs, batch_first=True, padding_value=1.),
                     ray_counts=torch.tensor(counts, dtype=torch.long))
        present = ['noise_level' in item for item in items]
        if any(present) and not all(present):
            raise ValueError('смешаны объекты с SNR и без SNR')
        if all(present):
            level = torch.stack([torch.as_tensor(i['noise_level']).float().reshape(()) for i in items])
            if not torch.isfinite(level).all():
                raise ValueError('метки SNR должны быть конечными')
            batch['noise_level'] = level
        return batch


def delay_sequence_loss(prediction, target, ray_counts, *, max_delay_ns,
                        delay_unit_ns=1000., eos_weight=1.):
    """target уже сдвинут: [tau_1,...,tau_K,EOS,pad,...].

    Средний MSE лучей по каждому объекту + eos_weight*MSE EOS.
    Только физические задержки переводятся в delay_unit_ns; EOS безразмерен.
    Объект без лучей имеет нулевой вклад в ray_mse и обычный вклад EOS.
    """
    if (not math.isfinite(max_delay_ns) or max_delay_ns <= 0 or
            not math.isfinite(delay_unit_ns) or delay_unit_ns <= 0 or
            not math.isfinite(eos_weight) or eos_weight <= 0):
        raise ValueError('масштабы и eos_weight должны быть конечными и положительными')
    if prediction.ndim != 2 or prediction.shape != target.shape or not prediction.numel():
        raise ValueError('prediction и target должны иметь одинаковую непустую форму [B,T]')
    counts = torch.as_tensor(ray_counts, device=prediction.device)
    if counts.dtype not in (torch.int32, torch.int64) or counts.shape != (prediction.shape[0],):
        raise ValueError('ray_counts должен быть целым [B]')
    if torch.any(counts < 0) or torch.any(counts >= prediction.shape[1]):
        raise ValueError('в target должно быть место для EOS каждого объекта')
    pos = torch.arange(prediction.shape[1], device=prediction.device)[None, :]
    ray_mask = pos < counts[:, None]
    eos_prediction = prediction.gather(1, counts[:, None]).squeeze(1)
    eos_target = target.gather(1, counts[:, None]).squeeze(1)
    if not torch.all(eos_target == 1):
        raise ValueError('в позиции ray_counts должен находиться EOS=1')
    if (not torch.isfinite(prediction[ray_mask]).all() or
            not torch.isfinite(target[ray_mask]).all() or
            not torch.isfinite(eos_prediction).all()):
        raise ValueError('NaN/Inf в настоящих задержках или EOS')
    # Маскируем ДО квадрата: NaN в неиспользуемом padding не портит лосс.
    errors = torch.where(ray_mask, prediction - target, torch.zeros_like(prediction))
    errors_ns = errors * max_delay_ns
    counts_float = counts.clamp_min(1).to(prediction.dtype)
    ray_mse = ((errors_ns / delay_unit_ns).square().sum(1) / counts_float).mean()
    eos_mse = (eos_prediction - 1.).square().mean()
    loss = ray_mse + eos_weight * eos_mse
    return loss, dict(ray_mse=ray_mse, eos_mse=eos_mse,
                      squared_error_ns=errors_ns.square().sum(),
                      absolute_error_ns=errors_ns.abs().sum(),
                      num_rays=counts.sum(), eos_prediction=eos_prediction)


def snr_regression_loss(prediction, target, scale_db=20.):
    """Масштабированный MSE по номинальному SNR в дБ; выход сети остаётся в дБ."""
    if not math.isfinite(scale_db) or scale_db <= 0:
        raise ValueError('scale_db должен быть конечным и положительным')
    if prediction.ndim != 1 or prediction.shape != target.shape or not prediction.numel():
        raise ValueError('SNR prediction и target должны иметь форму [B]')
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError('NaN/Inf в SNR')
    return ((prediction - target) / scale_db).square().mean()
