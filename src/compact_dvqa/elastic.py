"""Elastic attention-guided KV reuse for single-image LLaDA-V generation.

Algorithm reference: VILA-Lab/Elastic-Cache (Apache-2.0).
The language layer operations follow ML-GSAI/LLaDA-V (Apache-2.0).
"""
import math

import torch
import torch.nn.functional as F


def stable_unique(values):
    return values.new_tensor(list(dict.fromkeys(values.tolist())))


class ElasticCache:
    """A request-local cache querying all remaining MASKs and tracked tokens."""

    def __init__(self, gamma=0.9, track_num=1):
        self.gamma, self.track_num = gamma, track_num
        self.layers = {}
        self.track = None
        self.trace = []
        self.query_rows = 0
        self.projection_rows = 0

    def begin(self, length, masked, newly_decoded):
        self.length, self.masked = length, masked
        self.next_track = []
        self.track = masked[:0] if self.track is None else self.track
        self.boundary = 0 if not self.layers else len(self.layers)
        self.positions = (torch.arange(length, device=masked.device) if not self.layers
                          else stable_unique(torch.cat((self.track, newly_decoded, masked))))
        self.reused_layers = 0
        self.triggers = []

    def before_layer(self, index, hidden):
        previous = self.layers.get(index)
        refreshed = index >= self.boundary or previous is None
        if previous is None or hidden.shape[1] == self.length:
            full = hidden
        else:
            full = previous['hidden'].clone()
            full.index_copy_(1, self.positions, hidden)
        active = full if refreshed else hidden
        self.query_rows += active.shape[1]
        positions = (torch.arange(self.length, device=hidden.device)
                     if refreshed else self.positions)
        return active, positions.unsqueeze(0), full.detach().clone(), previous, refreshed

    def attention(self, index, layer, hidden, positions, full_hidden, previous, refreshed):
        from llava.model.language_model.modeling_llada import apply_rotary_pos_emb, repeat_kv

        batch, count, _ = hidden.shape
        q = layer.q_proj(hidden).view(batch, count, layer.num_heads, layer.head_dim).transpose(1, 2)
        k = layer.k_proj(hidden).view(batch, count, layer.num_key_value_heads, layer.head_dim).transpose(1, 2)
        v = layer.v_proj(hidden).view(batch, count, layer.num_key_value_heads, layer.head_dim).transpose(1, 2)
        cos, sin = layer.rotary_emb(v, positions)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if refreshed:
            full_q, full_k, full_v = q, k, v
        else:
            full_q, full_k, full_v = (previous[name].clone() for name in ('query', 'key', 'value'))
            full_q.index_copy_(2, self.positions, q)
            full_k.index_copy_(2, self.positions, k)
            full_v.index_copy_(2, self.positions, v)
            self.reused_layers += 1
        keys = repeat_kv(full_k, layer.num_key_value_groups)
        values = repeat_kv(full_v, layer.num_key_value_groups)
        weights = torch.matmul(q, keys.transpose(2, 3)) / math.sqrt(layer.head_dim)
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
        if refreshed:
            mask_rows = self.masked
        else:
            lookup = {position: row for row, position in enumerate(self.positions.tolist())}
            track_rows = self.track.new_tensor([lookup[p] for p in self.track.tolist()])
            mask_rows = self.masked.new_tensor([lookup[p] for p in self.masked.tolist()])
            if self.track.numel():
                past_q = previous['query'].index_select(2, self.track)
                past_k = repeat_kv(previous['key'], layer.num_key_value_groups)
                past_attention = torch.softmax(
                    torch.matmul(past_q, past_k.transpose(-2, -1)) / math.sqrt(layer.head_dim), dim=-1)
                monitor = F.cosine_similarity(past_attention, weights.index_select(2, track_rows), dim=1).mean()
                if float(monitor) < self.gamma:
                    self.boundary = min(self.boundary, index + 1)
                    self.triggers.append(index)
        importance = weights.index_select(2, mask_rows).sum(dim=(0, 1, 2))
        importance.index_fill_(0, self.masked, 0.0)
        self.next_track.append(importance.topk(min(self.track_num, importance.numel())).indices)
        self.layers[index] = {'hidden': full_hidden, 'query': full_q.detach().clone(),
                              'key': full_k.detach().clone(), 'value': full_v.detach().clone()}
        output = torch.matmul(weights, values).transpose(1, 2).contiguous().reshape(batch, count, layer.hidden_size)
        return layer.o_proj(output)

    def forward(self, model, embeds):
        hidden = embeds.index_select(1, self.positions)
        for index, layer in enumerate(model.model.layers):
            hidden, positions, full, previous, refreshed = self.before_layer(index, hidden)
            residual = hidden
            hidden = self.attention(index, layer.self_attn, layer.input_layernorm(hidden),
                                    positions, full, previous, refreshed)
            hidden = residual + hidden
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        hidden = model.model.norm(hidden)
        self.projection_rows += hidden.shape[1]
        logits = model.lm_head(hidden).float()
        if logits.shape[1] != self.length:
            restored = logits.new_zeros((1, self.length, logits.shape[-1]))
            restored.index_copy_(1, self.positions, logits)
            logits = restored
        self.track = stable_unique(torch.cat(self.next_track))
        self.trace.append({'query_tokens': len(self.positions), 'refresh_start_layer': self.boundary,
                           'reused_layers': self.reused_layers, 'trigger_layers': self.triggers})
        return logits
