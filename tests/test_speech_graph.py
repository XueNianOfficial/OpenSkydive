"""Offline CPU fixtures with the same recurrent/attention layer API as the frozen model."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from openskydive.speech_intent.backbone import eager
from openskydive.speech_intent.cache import FULL_WIDTH, PREFIX_WIDTH, Prompt, fallback_reason
from openskydive.speech_intent.graph import Runner


class TinyRoot(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
        config = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=32,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1,
            linear_num_value_heads=2, rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                                      "partial_rotary_factor": 1.0},
            use_cache=False,
        )
        config._attn_implementation = "sdpa"
        self.model = TinyBase(Qwen3_5TextModel(config))
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, logits_to_keep, **kwargs):
        h = self.model(**kwargs).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h[:, -logits_to_keep:]))


class TinyBase(nn.Module):
    def __init__(self, language_model):
        super().__init__()
        self.language_model = language_model

    def forward(self, **kwargs):
        return self.language_model(**kwargs)


def message(n: int, bump: int = 0):
    return Prompt(tuple((i + 7 + int(i >= PREFIX_WIDTH)*bump) % 63 + 1 for i in range(n)), n-10)


def test_cache_guards_the_complete_token_prefix_and_real_positions():
    p = message(243)
    prefix = p.ids[:PREFIX_WIDTH]
    assert fallback_reason(p, prefix) is None
    assert fallback_reason(Prompt((0,) + p.ids[1:], p.user_end), prefix) == "different_tokens"
    assert fallback_reason(Prompt(p.ids, 185), prefix) == "readout_inside_prefix"
    assert fallback_reason(message(FULL_WIDTH+1), prefix) == "over_graph_width"
    with pytest.raises(ValueError):
        Prompt((1, 2), 1)


@torch.inference_mode()
def test_actual_qwen_layer_api_right_padding_and_revisions_on_cpu():
    # Small random weights only. No tokenizer, local checkpoint or CUDA used.
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(740511)
            net = SimpleNamespace(model=TinyRoot().eval(), letters=torch.arange(6))
        small, long = message(243), message(319, 11)
        reference = eager(net, [small])[0]
        big_reference = eager(net, [long])[0]
        assert reference.features.shape == (3, 2, 32)
        assert not torch.equal(reference.features[:, 0], reference.features[:, 1])
        candidates = eager(net, [small, long])
        for sample, expected in zip(candidates, (reference, big_reference), strict=True):
            torch.testing.assert_close(sample.features, expected.features, atol=1e-5, rtol=1e-4)
        for prefix in ((), small.ids[:PREFIX_WIDTH]):
            runner = Runner(net, prefix)
            with pytest.raises(RuntimeError, match="CUDA model"):
                runner.capture()
            prior = None
            for p, expected in ((small, reference), (long, big_reference), (small, reference)):
                actual, reason = runner.run(p)
                assert reason is None
                assert actual.raw_id == expected.raw_id
                torch.testing.assert_close(actual.features, expected.features, atol=2e-5, rtol=2e-4)
                assert actual.logits == pytest.approx(expected.logits, abs=2e-5)
                if p == small:
                    if prior is not None:
                        assert torch.equal(actual.features, prior.features)
                    prior = actual
                    runner.reset()
            if prefix:
                changed = Prompt((0,) + small.ids[1:], small.user_end)
                actual, reason = runner.run(changed)
                assert reason == "different_tokens"
                assert torch.equal(actual.features, eager(net, [changed])[0].features)
            _, reason = runner.run(message(FULL_WIDTH+1))
            assert reason == "over_graph_width"
    finally:
        torch.set_num_threads(old)
