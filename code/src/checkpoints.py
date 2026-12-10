"""Чтение checkpoint обучения и проверка физической сетки данных."""
import torch
import math


def state_dict_from_checkpoint(saved):
    state = saved.get('model_state_dict')
    if not isinstance(state, dict) or not state:
        raise ValueError('checkpoint должен содержать непустой model_state_dict')
    return state


def load_checkpoint(path, *, bandwidth=None, carriers=None, task=None):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    state_dict_from_checkpoint(saved)
    config = saved['config']
    if task is not None and saved['task'] != task:
        raise ValueError(f'{path}: требуется checkpoint задачи {task}')
    if carriers is not None and config['carriers'] != carriers:
        raise ValueError(f'{path}: число поднесущих не соответствует данным')
    if bandwidth is not None and not math.isclose(config['bandwidth_mhz'] * 1e6, bandwidth):
        raise ValueError(f'{path}: полоса не соответствует данным')
    return saved
