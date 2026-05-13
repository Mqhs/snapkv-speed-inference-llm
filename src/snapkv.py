import math
import torch

def snap_kv(query_states, key_states, value_states,
            window_size=32, max_capacity_prompt=256, kernel_size=5):
    bsz, num_heads, seq_len, head_dim = key_states.shape
    if seq_len <= max_capacity_prompt:
        return key_states, value_states

    prefix_len = seq_len - window_size
    prefix_key = key_states[..., :prefix_len, :]
    prefix_value = value_states[..., :prefix_len, :]
    obs_query = query_states[..., -window_size:, :]

    attn_scores = torch.matmul(obs_query, prefix_key.transpose(-2, -1)) / math.sqrt(head_dim)
    attn_weights = torch.softmax(attn_scores, dim=-1)
    importance = attn_weights.mean(dim=2).mean(dim=1)

    if kernel_size > 1:
        importance = importance.unsqueeze(1)
        importance = torch.nn.functional.avg_pool1d(
            importance, kernel_size=kernel_size, stride=1, padding=kernel_size//2
        ).squeeze(1)

    num_keep = max_capacity_prompt - window_size - 4
    _, top_indices = torch.topk(importance, num_keep, dim=-1)
    top_indices, _ = top_indices.sort(dim=-1)

    
    head_idx = torch.arange(4, device=top_indices.device).unsqueeze(0).expand(bsz, -1)
    obs_idx = torch.arange(prefix_len, seq_len, device=top_indices.device).unsqueeze(0).expand(bsz, -1)

    kept_indices = torch.cat([head_idx, top_indices, obs_idx], dim=1)
    kept_indices, _ = kept_indices.sort(dim=1)

    kept_indices_expanded = kept_indices.unsqueeze(1).unsqueeze(-1).expand(-1, num_heads, -1, head_dim)
    compressed_keys = key_states.gather(dim=2, index=kept_indices_expanded)
    compressed_values = value_states.gather(dim=2, index=kept_indices_expanded)

    return compressed_keys, compressed_values