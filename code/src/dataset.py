"""QuaDRiGa MAT → CFR + AWGN → CIR; один файл содержит один канал и снимок."""
import glob
from pathlib import Path
import random

import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset

SIGNAL_POWER = 10.0


def read_channel(path):
    """Коэффициенты и задержки первой пары антенн (rx=0, tx=0)."""
    data = loadmat(path, simplify_cells=False)
    dims = np.asarray(data['ChannelDims']).ravel()
    if (not np.issubdtype(dims.dtype, np.integer) or not dims.size
            or np.any(dims <= 0) or np.prod(dims) != 1):
        raise ValueError(f'{path}: нужен один канал в MAT-файле')
    key = 'channel_00001_'
    coeffs, delays = np.asarray(data[key + 'Coeffs']), np.asarray(data[key + 'Delays'])
    if not np.issubdtype(coeffs.dtype, np.number):
        raise ValueError(f'{path}: коэффициенты должны быть числовыми')
    if not np.issubdtype(delays.dtype, np.number) or np.iscomplexobj(delays):
        raise ValueError(f'{path}: задержки должны быть вещественными')
    coeffs, delays = coeffs.astype(np.complex128), delays.astype(np.float64)
    if coeffs.ndim == 3:
        coeffs = coeffs[..., None]
    if delays.ndim in (1, 3):
        delays = delays[..., None]
    if coeffs.ndim != 4 or any(n < 1 for n in coeffs.shape) or coeffs.shape[-1] != 1:
        raise ValueError(f'{path}: Coeffs должны иметь форму [rx,tx,path,1]')
    individual = bool(np.asarray(data[key + 'IndividualDelays']).item())
    expected = coeffs.shape if individual else coeffs.shape[2:]
    if delays.shape != expected:
        raise ValueError(f'{path}: форма Delays {delays.shape}, ожидается {expected}')
    if not np.isfinite(coeffs).all() or not np.isfinite(delays).all() or np.any(delays < 0):
        raise ValueError(f'{path}: коэффициенты/задержки неконечны или задержки отрицательны')
    return coeffs[0, 0, :, 0], delays[0, 0, :, 0] if individual else delays[:, 0]


class ChannelsDataset(Dataset):
    target_unit = 'normalized'

    def __init__(self, dataset_path, bandwidth=18e6, carriers=1200, noise=None):
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError('bandwidth должен быть положительным')
        if isinstance(carriers, bool) or not isinstance(carriers, int) or carriers < 4:
            raise ValueError('carriers должен быть целым >=4')
        if noise is not None and (len(noise) != 2 or not np.isfinite(noise).all() or noise[0] > noise[1]):
            raise ValueError('noise должен быть парой конечных SNR (min,max)')
        self.bandwidth, self.carriers = bandwidth, carriers
        self.max_delay, self.noise = carriers / bandwidth, noise
        pattern = str(Path(dataset_path) / '*.mat') if Path(dataset_path).is_dir() else str(dataset_path)
        self.channels_paths = sorted(glob.glob(pattern, recursive=True))

    def __len__(self):
        return len(self.channels_paths)

    def __getitem__(self, index):
        path = self.channels_paths[index]
        coeffs, delays = read_channel(path)
        if np.any(delays >= self.max_delay):
            raise ValueError(f'{path}: задержки должны лежать в [0,N/B)')
        snr = np.random.uniform(*self.noise) if self.noise is not None else None
        # Фаза вычисляется с точностью float64 до преобразования входа сети в float32.
        frequency = np.arange(self.carriers) * self.bandwidth / self.carriers
        cfr = (coeffs[:, None] * np.exp(-2j * np.pi * delays[:, None] * frequency)).sum(axis=0)
        power = float(np.mean(np.abs(cfr) ** 2))
        if not np.isfinite(power) or power <= 0:
            raise ValueError(f'{path}: нельзя нормировать нулевой или неконечный CFR')
        cfr *= np.sqrt(SIGNAL_POWER / power)
        if snr is not None:
            variance = SIGNAL_POWER / 10 ** (snr / 10)
            cfr += np.sqrt(variance / 2) * (np.random.randn(self.carriers) + 1j * np.random.randn(self.carriers))
        cir = np.fft.ifft(cfr)
        result = dict(cir=torch.from_numpy(np.stack([cir.real, cir.imag])).float(),
                      delays=torch.from_numpy(np.sort(delays / self.max_delay, kind='stable')).float(),
                      id=str(path))
        if snr is not None:
            result['noise_level'] = torch.tensor(snr, dtype=torch.float32)
        return result


class SeededChannels(Dataset):
    """Шум определяется (seed, epoch, index), валидация использует epoch=0."""

    def __init__(self, dataset, seed):
        self.dataset, self.seed, self.epoch = dataset, seed, 0
        self.bandwidth, self.carriers = dataset.bandwidth, dataset.carriers
        self.max_delay, self.target_unit = dataset.max_delay, dataset.target_unit

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        seed = int(np.random.SeedSequence([self.seed, self.epoch, int(index)]).generate_state(1)[0])
        np_state, py_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(seed)
            random.seed(seed)
            return self.dataset[index]
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)
