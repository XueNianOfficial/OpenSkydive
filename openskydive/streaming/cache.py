"""Static, single-stream hybrid attention state for the installed Qwen3.5 layers."""

import torch

LIMIT = 256
PREFIX_TOKENS = 28
BLOCK = 48
TAIL = 64


def matching(ids, checkpoints):
    """Only whole, token-identical checkpoints can survive a text revision."""
    for n in sorted(checkpoints, reverse=True):
        if ids[:n] == checkpoints[n][0]:
            return n
    return 0


class Hybrid:
    """Only multi-token calls are supported. Cache storage never changes address."""

    def __init__(self, lm):
        cfg = lm.config
        linear = [i for i, s in enumerate(cfg.layer_types) if s == "linear_attention"]
        full = [i for i, s in enumerate(cfg.layer_types) if s == "full_attention"]
        self.lut = {
            layer: i for layers in (linear, full) for i, layer in enumerate(layers)
        }
        device = lm.embed_tokens.weight.device
        dtype = lm.embed_tokens.weight.dtype
        width = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        self.conv = torch.zeros(
            len(linear),
            1,
            width,
            cfg.linear_conv_kernel_dim,
            device=device,
            dtype=dtype,
        )
        self.rec = torch.zeros(
            len(linear),
            1,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            device=device,
            dtype=torch.float32,
        )
        self.kv = torch.zeros(
            len(full),
            2,
            1,
            cfg.num_key_value_heads,
            LIMIT + TAIL,
            cfg.head_dim,
            device=device,
            dtype=dtype,
        )
        self.buffers = (self.conv, self.rec, self.kv)
        self.positions = None

    def reset(self):
        for x in self.buffers:
            x.zero_()

    def snapshot(self):
        return tuple(x.clone() for x in self.buffers)

    def restore(self, state):
        for x, y in zip(self.buffers, state, strict=True):
            x.copy_(y)

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv[self.lut[layer_idx]]

    def update_conv_state(self, data, layer_idx, **kwargs):
        past = self.get_conv_state(layer_idx)
        both = torch.cat((past, data), -1)
        past.copy_(both[:, :, -past.size(-1) :])
        return both

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.rec[self.lut[layer_idx]]

    def update_recurrent_state(self, data, layer_idx):
        self.get_recurrent_state(layer_idx).copy_(data)

    def get_recurrent_states_to_keep(self, layer_idx):
        return 0

    def update(self, keys, values, layer_idx, **kwargs):
        k, v = self.kv[self.lut[layer_idx]].unbind()
        k.index_copy_(2, self.positions, keys)
        v.index_copy_(2, self.positions, values)
        return k, v
