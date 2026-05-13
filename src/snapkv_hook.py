import functools
import torch
from .snapkv import snap_kv

def snapkv_pre_hook(module, args, kwargs, layer_idx=None,
                    window_size=32, max_capacity_prompt=256, kernel_size=5):
    if getattr(module, '_snapkv_compressed', False):
        return args, kwargs

    past_key_value = kwargs.get('past_key_value', None)
    if past_key_value is None:
        return args, kwargs

    if isinstance(past_key_value, tuple):
        key_states, value_states = past_key_value
    else:
        key_states = past_key_value.key_cache[layer_idx]
        value_states = past_key_value.value_cache[layer_idx]

    hidden_states = args[0]
    batch_size, q_len, _ = hidden_states.shape
    query = module.q_proj(hidden_states)
    num_heads = module.num_attention_heads
    head_dim = module.head_size
    query = query.view(batch_size, q_len, num_heads, head_dim).transpose(1, 2)

    compressed_key, compressed_value = snap_kv(query, key_states, value_states,
                                               window_size, max_capacity_prompt, kernel_size)

    if isinstance(past_key_value, tuple):
        kwargs['past_key_value'] = (compressed_key, compressed_value)
    else:
        past_key_value.key_cache[layer_idx] = compressed_key
        past_key_value.value_cache[layer_idx] = compressed_value

    # 标记该层已经压缩
    module._snapkv_compressed = True
    return args, kwargs

def register_snapkv_hooks(model, window_size=32, max_capacity_prompt=256, kernel_size=5):
    for name, module in model.named_modules():
        if "attention" in name.lower() and hasattr(module, 'register_forward_pre_hook'):
            layer_idx = int(name.split('.')[2])
            module._snapkv_compressed = False
            hook = functools.partial(snapkv_pre_hook, layer_idx=layer_idx,
                                     window_size=window_size,
                                     max_capacity_prompt=max_capacity_prompt,
                                     kernel_size=kernel_size)
            module.register_forward_pre_hook(hook, with_kwargs=True)

def remove_all_hooks(model):
    for name, module in model.named_modules():
        if hasattr(module, '_forward_pre_hooks'):
            module._forward_pre_hooks.clear()
        if hasattr(module, '_snapkv_compressed'):
            del module._snapkv_compressed