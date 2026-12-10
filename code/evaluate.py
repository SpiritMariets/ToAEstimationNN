"""Оценка ESPRIT и нейросетей на одних и тех же шумных CIR."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from src.checkpoints import load_checkpoint, state_dict_from_checkpoint
from src.dataset import ChannelsDataset, SeededChannels
from src.evaluation import (FrozenDataset, evaluate_dataset, torch_predictor,
                            conditioned_torch_predictor)
from src.model import MPDelayTransformer, NoiseLevelEstimator


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--data', help='папка или glob MAT-файлов, в кавычках')
    source.add_argument('--from-cache', type=Path)
    p.add_argument('--baseline-checkpoint', type=Path)
    p.add_argument('--conditioned-checkpoint', type=Path)
    p.add_argument('--snr-checkpoint', type=Path)
    p.add_argument('--conditioned-variants', nargs='+', choices=['oracle', 'estimated'],
                   default=['oracle', 'estimated'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--bandwidth-mhz', type=float)
    p.add_argument('--carriers', type=int)
    noise = p.add_mutually_exclusive_group()
    noise.add_argument('--snr-db', type=float)
    noise.add_argument('--snr-range', type=float, nargs=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--m', type=int, default=512)
    p.add_argument('--mdl-eps', type=float, default=1e-15)
    p.add_argument('--tolerance-ns', type=float, default=2.)
    p.add_argument('--cutoff-ns', type=float, default=20.)
    p.add_argument('--max-len', type=int, default=50)
    p.add_argument('--threshold', type=float, default=.95)
    p.add_argument('--save-signals', type=Path)
    p.add_argument('--limit', type=int)
    args = p.parse_args(argv)
    try:
        if not 0 <= args.seed < 2**32 or args.cpu_threads < 1 or args.max_len < 1 or not 0 < args.threshold < 1:
            raise ValueError('некорректный seed/cpu-threads/max-len/threshold')
        if args.snr_checkpoint and not args.conditioned_checkpoint:
            raise ValueError('snr-checkpoint используется вместе с conditioned-checkpoint')
        torch.set_num_threads(args.cpu_threads)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        noise_range = args.snr_range
        if args.snr_db is not None:
            noise_range = [args.snr_db, args.snr_db]
        if noise_range is not None and (not np.isfinite(noise_range).all() or noise_range[0] > noise_range[1]):
            raise ValueError('неверный диапазон SNR')
        if args.from_cache:
            if noise_range is not None:
                raise ValueError('в кеше уже есть шум; SNR повторно не задаётся')
            dataset = FrozenDataset(args.from_cache)
            bandwidth = dataset.bandwidth if args.bandwidth_mhz is None else args.bandwidth_mhz * 1e6
            carriers = dataset.carriers if args.carriers is None else args.carriers
        else:
            bandwidth = 18e6 if args.bandwidth_mhz is None else args.bandwidth_mhz * 1e6
            carriers = 1200 if args.carriers is None else args.carriers
            raw = ChannelsDataset(args.data, bandwidth, carriers,
                                  tuple(noise_range) if noise_range is not None else None)
            if args.output.resolve() in {Path(x).resolve() for x in raw.channels_paths}:
                raise ValueError('output совпадает с входным MAT-файлом')
            dataset = SeededChannels(raw, args.seed)
        scale = dataset.max_delay
        checkpoints = [x for x in (args.baseline_checkpoint, args.conditioned_checkpoint, args.snr_checkpoint) if x]
        if args.output.resolve() in [x.resolve() for x in checkpoints]:
            raise ValueError('output совпадает с checkpoint')
        for cache in (args.from_cache, args.save_signals):
            if cache and args.output.resolve() == (cache / 'manifest.json').resolve():
                raise ValueError('output совпадает с manifest кеша')
        device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        common = dict(device=device, delay_scale_seconds=scale, max_len=args.max_len, threshold=args.threshold)
        predictors = {}

        def load(path, task):
            return load_checkpoint(path, bandwidth=bandwidth, carriers=carriers, task=task)

        if args.baseline_checkpoint:
            saved = load(args.baseline_checkpoint, 'baseline')
            base = MPDelayTransformer(**saved['model_kwargs'])
            base.load_state_dict(state_dict_from_checkpoint(saved), strict=True)
            predictors['transformer'] = torch_predictor(base, **common)
        if args.conditioned_checkpoint:
            saved = load(args.conditioned_checkpoint, 'conditioned')
            conditioned = MPDelayTransformer(**saved['model_kwargs'], use_snr=True)
            conditioned.load_state_dict(state_dict_from_checkpoint(saved), strict=True)
            if 'oracle' in args.conditioned_variants:
                predictors['transformer_snr_oracle'] = conditioned_torch_predictor(conditioned, mode='oracle', **common)
            if 'estimated' in args.conditioned_variants:
                if not args.snr_checkpoint:
                    raise ValueError('estimated требует --snr-checkpoint')
                saved_snr = load(args.snr_checkpoint, 'snr')
                cnn = NoiseLevelEstimator(width=saved_snr['config']['noise_width'])
                cnn.load_state_dict(state_dict_from_checkpoint(saved_snr), strict=True)
                predictors['transformer_snr_estimated'] = conditioned_torch_predictor(
                    conditioned, mode='estimated', noise_model=cnn, **common)
        report = evaluate_dataset(dataset, predictors, bandwidth=bandwidth, carriers=carriers,
                                  m=args.m, mdl_eps=args.mdl_eps, tolerance_ns=args.tolerance_ns,
                                  cutoff_ns=args.cutoff_ns, limit=args.limit, save_signals=args.save_signals)
        report['configuration'].update(seed=args.seed, max_len=args.max_len, threshold=args.threshold,
            requested_snr_range_db=noise_range, torch_version=str(torch.__version__),
            checkpoint_sha256={str(x): hashlib.sha256(x.read_bytes()).hexdigest() for x in checkpoints})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, AttributeError, KeyError) as exc:
        p.error(str(exc))
    print(json.dumps(report['methods'], indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
