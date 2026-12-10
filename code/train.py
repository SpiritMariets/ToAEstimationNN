"""Обучение Transformer задержек, оценщика SNR и условной модели."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.losses import DelayCollate, delay_sequence_loss, snr_regression_loss


from src.dataset import ChannelsDataset, SeededChannels
from src.checkpoints import load_checkpoint, state_dict_from_checkpoint

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def rng_state():
    s = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                numpy=dict(name=s[0], keys=s[1].tolist(), pos=s[2], has_gauss=s[3], cached=s[4]),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    s = state['numpy']
    np.random.set_state((s['name'], np.asarray(s['keys'], dtype=np.uint32),
                         s['pos'], s['has_gauss'], s['cached']))
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def run_epoch(model, loader, device, args, max_delay_ns, optimizer=None,
              noise_model=None, autoregressive_count=0):
    training = optimizer is not None
    model.train(training)
    if noise_model is not None:
        noise_model.eval()
    accum = dict(loss=0., ray_mse=0., eos_mse=0., squared_error_ns=0.,
                 absolute_error_ns=0., num_rays=0, eos_hits=0,
                 snr_squared_error=0., snr_absolute_error=0., snr_bias=0.)
    seen, true_sets, pred_sets = 0, [], []
    start = time.perf_counter()
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    with torch.set_grad_enabled(training):
        for raw in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
            src = batch['cir']
            size = src.shape[0]
            if training:
                optimizer.zero_grad(set_to_none=True)
            condition = None
            if args.task == 'snr':
                if 'noise_level' not in batch:
                    raise ValueError('для обучения SNR нужны метки noise_level из ChannelsDataset')
                estimate = model(src)
                error = estimate - batch['noise_level']
                loss = snr_regression_loss(estimate, batch['noise_level'], args.snr_scale_db)
                accum['snr_squared_error'] += error.detach().square().sum().item()
                accum['snr_absolute_error'] += error.detach().abs().sum().item()
                accum['snr_bias'] += error.detach().sum().item()
            else:
                if args.task == 'conditioned':
                    if args.conditioning == 'oracle':
                        if 'noise_level' not in batch:
                            raise ValueError('oracle требует метки noise_level')
                        condition = batch['noise_level']
                    else:
                        with torch.no_grad():
                            condition = noise_model(src).detach()
                # Teacher forcing: вход [SOS,tau_1,...], цель [tau_1,...,EOS].
                target = batch['delays'][:, 1:]
                decoder_input = batch['delays'][:, :-1]
                if args.task == 'baseline':
                    output = model(src, decoder_input)
                else:
                    output = model(src, decoder_input, noise_level=condition)
                loss, details = delay_sequence_loss(
                    output, target, batch['ray_counts'], max_delay_ns=max_delay_ns,
                    delay_unit_ns=args.delay_unit_ns, eos_weight=args.eos_weight)
                for key in ('ray_mse', 'eos_mse'):
                    accum[key] += details[key].detach().item() * size
                for key in ('squared_error_ns', 'absolute_error_ns', 'num_rays'):
                    accum[key] += details[key].detach().item()
                accum['eos_hits'] += (details['eos_prediction'].detach() >= args.threshold).sum().item()
            if not torch.isfinite(loss):
                raise FloatingPointError('получен неконечный loss')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], args.grad_clip,
                    error_if_nonfinite=True)
                optimizer.step()
            accum['loss'] += loss.detach().item() * size
            seen += size
            # Только валидация: те же src, без нового __getitem__ и нового шума.
            if not training and args.task != 'snr':
                take = min(size, autoregressive_count - len(pred_sets))
                for i in range(max(take, 0)):
                    kw = dict(max_len=args.max_len, threshold=args.threshold,
                              scale_factor=max_delay_ns)
                    if args.task == 'conditioned':
                        kw['noise_level'] = condition[i:i+1]
                    predicted_ns = model.predict(src[i:i+1], **kw)
                    count = int(batch['ray_counts'][i].item())
                    truth_ns = target[i, :count] * max_delay_ns
                    pred_sets.append(predicted_ns.detach().cpu().double().numpy())
                    true_sets.append(truth_ns.detach().cpu().double().numpy())
    if not seen:
        raise ValueError('пустой DataLoader')
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    result = dict(loss=accum['loss'] / seen, num_channels=seen,
                  epoch_seconds=time.perf_counter() - start)
    if args.task == 'snr':
        result.update(snr_rmse_db=math.sqrt(accum['snr_squared_error']/seen),
                      snr_mae_db=accum['snr_absolute_error']/seen,
                      snr_bias_db=accum['snr_bias']/seen)
    else:
        count = accum['num_rays']
        result.update(ray_mse=accum['ray_mse']/seen, eos_mse=accum['eos_mse']/seen,
                      teacher_rmse_ns=math.sqrt(accum['squared_error_ns']/count) if count else None,
                      teacher_mae_ns=accum['absolute_error_ns']/count if count else None,
                      teacher_eos_rate=accum['eos_hits']/seen)
        if pred_sets:
            from src.metrics import evaluate_delay_sets
            result['autoregressive'] = evaluate_delay_sets(
                true_sets, pred_sets, tolerance=args.tolerance_ns,
                cutoff=args.cutoff_ns, p=2.)['summary']
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['baseline', 'snr', 'conditioned'], required=True)
    p.add_argument('--train', required=True, help='glob MAT-файлов обучения, в кавычках')
    p.add_argument('--val', required=True, help='отдельный glob валидации, в кавычках')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bandwidth-mhz', type=float, default=18.)
    p.add_argument('--carriers', type=int, default=1200)
    p.add_argument('--snr-range', type=float, nargs=2, default=[0., 30.])
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--device', default='auto')
    p.add_argument('--lr', type=float, help='по умолчанию baseline=3e-4, snr=1e-3, conditioned=1e-4')
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--grad-clip', type=float, default=1.)
    p.add_argument('--patience', type=int, default=10, help='0 отключает early stopping')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model-kwargs', default='{}', help='JSON параметров Transformer')
    p.add_argument('--model-config', type=Path, help='JSON-файл параметров Transformer')
    p.add_argument('--noise-width', type=int, default=16)
    p.add_argument('--conditioning', choices=['oracle', 'estimated'], default='oracle')
    p.add_argument('--init-checkpoint', type=Path, help='для conditioned: обученный baseline или conditioned')
    p.add_argument('--snr-checkpoint', type=Path, help='обязателен для conditioning=estimated')
    p.add_argument('--train-all', action='store_true', help='дообучать весь conditioned Transformer; иначе только эмбеддинг')
    p.add_argument('--resume', type=Path, help='продолжить обучение из last.pt с состоянием optimizer/RNG')
    p.add_argument('--delay-unit-ns', type=float, default=1000.)
    p.add_argument('--eos-weight', type=float, default=1.)
    p.add_argument('--snr-scale-db', type=float, default=20.)
    p.add_argument('--threshold', type=float, default=.95)
    p.add_argument('--max-len', type=int, default=50)
    p.add_argument('--val-autoreg-count', type=int, default=16, help='0 отключает авторегрессионную проверку')
    p.add_argument('--val-autoreg-every', type=int, default=5)
    p.add_argument('--tolerance-ns', type=float, default=2.)
    p.add_argument('--cutoff-ns', type=float, default=20.)
    return p


def train(args):
    if not 0 <= args.seed < 2**32:
        raise ValueError('seed должен быть от 0 до 2**32-1')
    positive = ['epochs', 'batch_size', 'cpu_threads', 'noise_width', 'carriers',
                'bandwidth_mhz', 'grad_clip', 'delay_unit_ns', 'eos_weight',
                'snr_scale_db', 'max_len', 'val_autoreg_every', 'cutoff_ns']
    for name in positive:
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(name + ' должен быть положительным')
    if args.workers < 0 or args.patience < 0 or args.val_autoreg_count < 0:
        raise ValueError('workers/patience/val-autoreg-count должны быть >=0')
    if not 0 < args.threshold < 1 or not 0 <= args.weight_decay < math.inf:
        raise ValueError('нужны 0<threshold<1 и конечный weight-decay>=0')
    if (not np.isfinite(args.snr_range).all() or args.snr_range[0] > args.snr_range[1] or
            not math.isfinite(args.tolerance_ns) or args.tolerance_ns < 0):
        raise ValueError('некорректный диапазон SNR или tolerance-ns')
    if args.lr is None:
        args.lr = dict(baseline=3e-4, snr=1e-3, conditioned=1e-4)[args.task]
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('lr должен быть положительным')
    if args.init_checkpoint and args.resume:
        raise ValueError('выберите init-checkpoint или resume')
    if args.task != 'conditioned' and (args.init_checkpoint or args.snr_checkpoint or args.train_all):
        raise ValueError('init-checkpoint/snr-checkpoint/train-all предназначены для conditioned')
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if args.model_config and args.model_kwargs != '{}':
        raise ValueError('выберите model-config либо model-kwargs')
    model_kwargs = json.loads(args.model_config.read_text() if args.model_config else args.model_kwargs)
    if not isinstance(model_kwargs, dict):
        raise ValueError('model-kwargs должен быть JSON-объектом')
    datasets = [ChannelsDataset(dataset_path=pattern, bandwidth=args.bandwidth_mhz * 1e6,
                             carriers=args.carriers, noise=tuple(args.snr_range))
                for pattern in (args.train, args.val)]
    if any(not len(ds) for ds in datasets):
        raise ValueError('пустая обучающая или валидационная выборка: проверьте glob')
    paths = [[str(Path(p).resolve()) for p in ds.channels_paths] for ds in datasets]
    if set(paths[0]) & set(paths[1]):
        raise ValueError('обнаружено пересечение файлов train и val')
    scale_ns = args.carriers / (args.bandwidth_mhz * 1e6) * 1e9
    for ds in datasets:
        if not math.isclose(ds.max_delay * 1e9, scale_ns, rel_tol=1e-9):
            raise ValueError('max_delay Dataset противоречит carriers/bandwidth')
    for name in ('history.jsonl', 'last.pt', 'best.pt'):
        if (args.output / name).exists() and args.resume is None:
            raise ValueError('каталог уже содержит обучение; используйте другой output или --resume')
    noise_model = None
    if args.task == 'baseline':
        from src.model import MPDelayTransformer
        model = MPDelayTransformer(**model_kwargs)
    else:
        from src.model import MPDelayTransformer, NoiseLevelEstimator
        if args.task == 'snr':
            model = NoiseLevelEstimator(width=args.noise_width)
        else:
            model = MPDelayTransformer(**model_kwargs, use_snr=True)
            if not args.init_checkpoint and not args.resume:
                raise ValueError('conditioned требует init-checkpoint обученного baseline или resume')
            if args.init_checkpoint:
                initial = load_checkpoint(args.init_checkpoint, bandwidth=args.bandwidth_mhz * 1e6,
                                          carriers=args.carriers)
                if initial.get('task') == 'snr':
                    raise ValueError('init-checkpoint должен содержать Transformer, не оценщик SNR')
                model.initialize_backbone(state_dict_from_checkpoint(initial))
            if not args.train_all:
                model.train_noise_embedding_only()
            if args.conditioning == 'estimated':
                if not args.snr_checkpoint:
                    raise ValueError('conditioning=estimated требует snr-checkpoint')
                saved = load_checkpoint(args.snr_checkpoint, bandwidth=args.bandwidth_mhz * 1e6,
                                        carriers=args.carriers, task='snr')
                noise_model = NoiseLevelEstimator(width=saved['config']['noise_width'])
                noise_model.load_state_dict(saved.get('noise_state_dict', state_dict_from_checkpoint(saved)))
                noise_model.to(device).eval()
                noise_model.requires_grad_(False)
    model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=3)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config['model_kwargs'] = model_kwargs
    config['dataset_path_hashes'] = [hashlib.sha256('\n'.join(p).encode()).hexdigest() for p in paths]
    config['snr_checkpoint_sha256'] = file_hash(args.snr_checkpoint) if args.snr_checkpoint else None
    best, bad_epochs, start_epoch = float('inf'), 0, 0
    if args.resume:
        saved = load_checkpoint(args.resume)
        for key in ('task', 'model_kwargs', 'conditioning', 'train_all', 'bandwidth_mhz', 'carriers',
                    'snr_range', 'seed', 'batch_size', 'delay_unit_ns', 'eos_weight', 'snr_scale_db',
                    'threshold', 'max_len', 'dataset_path_hashes',
                    'noise_width', 'snr_checkpoint_sha256', 'weight_decay', 'grad_clip'):
            if config[key] != saved['config'][key]:
                raise ValueError('resume: изменена настройка ' + key)
        model.load_state_dict(saved['model_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        best, bad_epochs, start_epoch = saved['best_val_loss'], saved['bad_epochs'], saved['epoch']
        restore_rng(saved['rng_state'])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, items in zip(('train_files.txt', 'val_files.txt'), paths):
        (args.output / name).write_text('\n'.join(items) + '\n')
    (args.output / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    wrapped = [SeededChannels(datasets[0], args.seed), SeededChannels(datasets[1], args.seed + 1)]
    collate = DelayCollate(args.threshold, args.max_len)
    generator = torch.Generator()
    common = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate,
                  pin_memory=torch.device(device).type == 'cuda', persistent_workers=False)
    train_loader = DataLoader(wrapped[0], shuffle=True, generator=generator, **common)
    val_loader = DataLoader(wrapped[1], shuffle=False, generator=torch.Generator().manual_seed(args.seed), **common)
    print(json.dumps(dict(device=str(device), task=args.task, train=len(datasets[0]), val=len(datasets[1]),
                          trainable_parameters=sum(p.numel() for p in parameters)), ensure_ascii=False), flush=True)
    for epoch in range(start_epoch, args.epochs):
        wrapped[0].epoch = epoch
        generator.manual_seed(args.seed + epoch)
        train_stats = run_epoch(model, train_loader, device, args, scale_ns, optimizer, noise_model)
        autoreg_count = args.val_autoreg_count if epoch == 0 or (epoch + 1) % args.val_autoreg_every == 0 else 0
        val_stats = run_epoch(model, val_loader, device, args, scale_ns,
                              noise_model=noise_model, autoregressive_count=autoreg_count)
        scheduler.step(val_stats['loss'])
        improved = val_stats['loss'] < best
        if improved:
            best, bad_epochs = val_stats['loss'], 0
        else:
            bad_epochs += 1
        record = dict(epoch=epoch + 1, lr=optimizer.param_groups[0]['lr'],
                      train=train_stats, val=val_stats, best_val_loss=best)
        checkpoint = dict(epoch=epoch + 1, task=args.task, config=config, model_kwargs=model_kwargs,
                          model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                          scheduler_state_dict=scheduler.state_dict(), best_val_loss=best,
                          bad_epochs=bad_epochs, rng_state=rng_state(), metrics=record,
                          torch_version=str(torch.__version__))
        if args.task == 'snr':
            checkpoint['noise_state_dict'] = model.state_dict()
        elif noise_model is not None:
            checkpoint['noise_state_dict'] = noise_model.state_dict()
        atomic_save(checkpoint, args.output / 'last.pt')
        if improved:
            atomic_save(checkpoint, args.output / 'best.pt')
        with (args.output / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        if args.patience and bad_epochs >= args.patience:
            print('Early stopping: валидационный loss не улучшается.', flush=True)
            break
    return model


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        train(args)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, AttributeError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
