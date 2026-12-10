"""Парная оценка: один вызов Dataset[i], один шумный CIR для всех методов."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .metrics import evaluate_delay_sets
from .esprit import esprit

def as_numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def vector(value, name):
    value = as_numpy(value)
    if value.ndim != 1 or np.iscomplexobj(value) or not np.issubdtype(value.dtype, np.number):
        raise ValueError(f'{name} должен быть одномерным вещественным массивом')
    value = value.astype(np.float64, copy=True)
    if not np.isfinite(value).all():
        raise ValueError(f'{name} содержит NaN/Inf')
    return value


def cir_hash(cir):
    return hashlib.sha256(np.asarray(cir, dtype='<f4').tobytes(order='C')).hexdigest()


class FrozenDataset:
    """Сохранённые шумные CIR, разметка и SNR с проверкой SHA-256."""
    target_unit = 'seconds'

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/'manifest.json').read_text())
        if self.manifest.get('schema_version') != 2:
            raise ValueError('неподдерживаемая версия кеша сигналов')
        self.bandwidth = self.manifest['bandwidth_hz']
        self.carriers = self.manifest['carriers']
        self.max_delay = self.manifest['normalization_scale_seconds']
        self.files = self.manifest['samples']
        if not self.files:
            raise ValueError('кеш сигналов пуст')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        info = self.files[index]
        filename = info['file']
        if Path(filename).name != filename:
            raise ValueError('имя файла кеша должно быть простым именем')
        path = self.directory/filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != info['payload_sha256']:
            raise ValueError(f'изменился сигнал или разметка кеша: {filename}')
        with np.load(path, allow_pickle=False) as data:
            cir, delays = data['cir'].copy(), data['delays_seconds'].copy()
            level = float(data['noise_level_db']) if 'noise_level_db' in data else None
        if cir_hash(cir) != info['signal_sha256']:
            raise ValueError(f'изменился сигнал в кеше: {filename}')
        result = dict(cir=cir, delays=delays, id=info['id'])
        if level is not None:
            if not np.isfinite(level):
                raise ValueError('неконечная метка SNR в кеше')
            result['noise_level'] = level
        return result


def evaluate_dataset(dataset, predictors, *, bandwidth=18e6, carriers=1200,
                            tolerance_ns=2., cutoff_ns=20., m=512,
                            mdl_eps=1e-15, limit=None, save_signals=None):
    """Один __getitem__, одна FFT и один ESPRIT для всех нейросетевых вариантов.

    predictors: {name: callable(CIR)->delays_seconds}. Oracle-адаптер помечается
    requires_snr=True и получает также keyword noise_level_db. Истинные задержки
    предикторам не передаются. Копии защищают вход от inplace-операций моделей.
    """
    if not isinstance(predictors, dict) or 'esprit' in predictors:
        raise ValueError('нужен словарь предикторов; имя esprit зарезервировано')
    if any(not isinstance(k, str) or not callable(v) for k,v in predictors.items()):
        raise ValueError('имена предикторов должны быть строками, значения — callable')
    if (not np.isfinite(bandwidth) or bandwidth <= 0 or isinstance(carriers,bool)
            or not isinstance(carriers,(int,np.integer)) or carriers < 4):
        raise ValueError('нужны положительная полоса и целое carriers >=4')
    if limit is not None and (isinstance(limit,bool) or not isinstance(limit,int) or limit < 1):
        raise ValueError('limit должен быть положительным целым')
    for key,expected in [('bandwidth',bandwidth),('carriers',carriers)]:
        if not np.isclose(getattr(dataset,key,expected),expected,rtol=1e-12,atol=0):
            raise ValueError(f'{key} Dataset не совпадает с параметрами оценки')
    target_unit = getattr(dataset,'target_unit','normalized')
    if target_unit not in ('normalized','seconds'):
        raise ValueError('неподдерживаемая единица истинных задержек')
    scale = getattr(dataset,'max_delay',carriers/bandwidth)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('масштаб задержек должен быть положительным')
    df = bandwidth/carriers
    kwargs = dict(m=m,eps=mdl_eps)
    esprit(np.zeros(carriers,complex),df,**kwargs)
    evaluate_delay_sets([[]],[[]],tolerance=tolerance_ns,cutoff=cutoff_ns)
    count = min(len(dataset),limit) if limit is not None else len(dataset)
    if not count:
        raise ValueError('выборка пуста')
    cache = None
    if save_signals is not None:
        cache = Path(save_signals);cache.mkdir(parents=True,exist_ok=False)
    manifest = dict(schema_version=2,bandwidth_hz=float(bandwidth),carriers=int(carriers),
                    normalization_scale_seconds=float(scale),samples=[])
    names = [*predictors,'esprit']
    values = {k:[] for k in names}; times = {k:[] for k in names}
    truths,details,snr_errors = [],[],{}
    for index in range(count):
        item = dataset[index]
        raw = as_numpy(item['cir'])
        if raw.shape != (2,carriers) or np.iscomplexobj(raw) or not np.issubdtype(raw.dtype,np.number):
            raise ValueError(f'образец {index}: нужен CIR [2,{carriers}] Re/Im')
        cir = np.array(raw,dtype=np.float32,copy=True,order='C')
        if not np.isfinite(cir).all():
            raise ValueError('CIR содержит NaN/Inf')
        truth = vector(item['delays'],'delays') * {'normalized':scale,'seconds':1.}[target_unit]
        if np.any(truth < 0) or np.any(truth >= 1/df):
            raise ValueError('истинные delays вне [0,1/delta_f); не передавайте SOS/EOS')
        level = item.get('noise_level')
        if level is not None:
            level_array = as_numpy(level)
            if level_array.size != 1 or not np.isfinite(level_array).all():
                raise ValueError('noise_level должен быть одним конечным SNR в дБ')
            level = float(level_array.reshape(-1)[0])
        if level is None and any(getattr(p,'requires_snr',False) for p in predictors.values()):
            raise ValueError('oracle требует истинный SNR; используйте шумный Dataset или кеш с метками')
        identity,digest = str(item.get('id',index)),cir_hash(cir)
        if cache is not None:
            filename = f'{index:08d}.npz';payload = dict(cir=cir,delays_seconds=truth)
            if level is not None:payload['noise_level_db'] = np.array(level)
            np.savez_compressed(cache/filename,**payload)
            manifest['samples'].append(dict(file=filename,id=identity,signal_sha256=digest,
                                            payload_sha256=hashlib.sha256((cache/filename).read_bytes()).hexdigest()))
        started = time.perf_counter()
        cfr = np.fft.fft(cir[0].astype(np.float64)+1j*cir[1].astype(np.float64))
        fft_seconds = time.perf_counter()-started
        row = dict(index=index,id=identity,signal_sha256=digest,noise_level_db=level,
                   estimated_snr_db={},esprit_failure=None)
        for name,predict in predictors.items():
            sync = getattr(predict,'synchronize',lambda:None);sync()
            started = time.perf_counter()
            output = (predict(cir.copy(),noise_level_db=level) if getattr(predict,'requires_snr',False)
                      else predict(cir.copy()))
            sync();times[name].append(time.perf_counter()-started)
            values[name].append(vector(output,name+' delays_seconds')*1e9)
            if getattr(predict,'snr_mode',None)=='estimated':
                estimate = float(predict.last_snr_db)
                row['estimated_snr_db'][name] = estimate
                if level is not None:snr_errors.setdefault(name,[]).append(estimate-level)
        started = time.perf_counter()
        try: es_output = esprit(cfr.copy(),df,**kwargs)
        except np.linalg.LinAlgError as exc:
            es_output = np.empty(0);row['esprit_failure'] = str(exc)
        times['esprit'].append(fft_seconds+time.perf_counter()-started)
        values['esprit'].append(vector(es_output,'ESPRIT delays_seconds')*1e9)
        truths.append(truth*1e9);details.append(row)
    if cache is not None:
        (cache/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    scored = {name:evaluate_delay_sets(truths,values[name],tolerance=tolerance_ns,
                                     cutoff=cutoff_ns,inference_seconds=times[name]) for name in names}
    scored['esprit']['summary']['failed_channels'] = sum(r['esprit_failure'] is not None for r in details)
    samples = []
    for i,info in enumerate(details):
        sample = {k:info[k] for k in ['index','id','signal_sha256','noise_level_db','estimated_snr_db']}
        sample.update(true_delays_ns=truths[i].tolist(),methods={})
        for name in names:
            stats = scored[name]['per_channel'][i]
            stats['predicted_delays_ns'] = values[name][i].tolist()
            failure = info['esprit_failure'] if name=='esprit' else None
            stats['status'] = 'failed' if failure else 'ok'
            if failure:stats['error'] = failure
            sample['methods'][name] = stats
        samples.append(sample)
    return dict(schema_version=2,configuration=dict(
        bandwidth_hz=float(bandwidth),carriers=int(carriers),delta_f_hz=df,target_unit=target_unit,
        normalization_scale_seconds=float(scale),delay_unit='ns',m=m,mdl_eps=mdl_eps,
        tolerance_ns=tolerance_ns,cutoff_ns=cutoff_ns,ospa_order=2,
        shared_input='one Dataset[i]; all NN=CIR float32; ESPRIT=FFT(the same CIR)',
        timing='batch=1; no warmup; NN includes transfers and SNR CNN when used; ESPRIT includes FFT and LS-ESPRIT with MDL',
        nn_devices={k:str(getattr(v,'device','custom predictor')) for k,v in predictors.items()},
        cached_signals=str(cache) if cache else None),
        methods={k:v['summary'] for k,v in scored.items()},samples=samples,
        snr_estimation={k:dict(num_channels=len(e),mae_db=float(np.mean(np.abs(e))),
                               rmse_db=float(np.sqrt(np.mean(np.square(e)))),bias_db=float(np.mean(e)))
                        for k,e in snr_errors.items()})


def torch_predictor(model, *, device=None, delay_scale_seconds=1.0,
                    max_len=50, threshold=0.95):
    """Прогноз Transformer по CIR без передачи истинных задержек."""
    import torch

    if not np.isfinite(delay_scale_seconds) or delay_scale_seconds <= 0:
        raise ValueError('delay_scale_seconds должен быть положительным')
    device = torch.device(device if device is not None else next(model.parameters()).device)
    model.to(device)
    model.eval()
    factor = delay_scale_seconds

    def predict(cir):
        src = torch.from_numpy(cir.copy()).unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            # scale_factor=1: нормировка снимается ровно один раз ниже.
            result = model.predict(src, max_len=max_len, threshold=threshold, scale_factor=1.0)
        return vector(result, 'model.predict') * factor

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    predict.synchronize = synchronize
    predict.device = device
    return predict


def conditioned_torch_predictor(model, *, mode, noise_model=None, device='cpu',
                                delay_scale_seconds=1.,max_len=50,threshold=.95):
    """Oracle получает только SNR-метку; estimated получает только CIR, включая CNN во время."""
    import torch
    if mode not in ('oracle','estimated') or (mode=='estimated' and noise_model is None):
        raise ValueError('нужен mode=oracle либо mode=estimated с noise_model')
    if not np.isfinite(delay_scale_seconds) or delay_scale_seconds <= 0:
        raise ValueError('неверный масштаб задержек')
    device = torch.device(device)
    model.to(device);model.eval()
    if noise_model is not None:
        noise_model.to(device);noise_model.eval()
    def predict(cir,noise_level_db=None):
        src = torch.from_numpy(cir.copy()).unsqueeze(0).to(device=device,dtype=torch.float32)
        with torch.inference_mode():
            if mode=='oracle':
                if noise_level_db is None or not np.isfinite(noise_level_db):
                    raise ValueError('oracle требует истинный конечный SNR')
                level = torch.tensor([noise_level_db],device=device,dtype=torch.float32)
            else:level = noise_model(src)
            predict.last_snr_db = float(level.reshape(-1)[0].item())
            output = model.predict(src,noise_level=level,max_len=max_len,
                                   threshold=threshold,scale_factor=1.)
        return vector(output,'conditioned model.predict')*delay_scale_seconds
    def synchronize():
        if device.type=='cuda':torch.cuda.synchronize(device)
    predict.synchronize=synchronize;predict.device=device
    predict.requires_snr=mode=='oracle';predict.snr_mode=mode;predict.last_snr_db=None
    return predict
