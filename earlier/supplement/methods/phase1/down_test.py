"""Tiny random CPU networks and synthetic tokenizer only. No downloads or output files."""
import os
import re
from types import SimpleNamespace
import numpy as np


def test():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import downstream as d
    import down_report as dr
    import inputs_phase as ip
    from transformers import Qwen3ForCausalLM, LlamaForCausalLM, Qwen3Config, LlamaConfig
    d.torch = torch
    torch.set_num_threads(1)
    torch.manual_seed(93061)

    class Vocab:
        def __init__(self):
            self.book = {}
        def encode(self, s, add_special_tokens=False):
            chunks = re.findall(r"<[|][^|]+[|]>|[a-zA-Z]+|.", s, re.S)
            if s in list("αβγδεζηθ"):
                chunks = ["Greek", *chunks]
            return [self.book.setdefault(v, len(self.book) + 5) for v in chunks]

    cfg = dict(vocab_size=512, hidden_size=24, num_hidden_layers=3, num_attention_heads=3,
               num_key_value_heads=1, head_dim=8, intermediate_size=32, max_position_embeddings=512,
               bos_token_id=1, eos_token_id=2, pad_token_id=0)
    for typ, config, model in [("q4", Qwen3Config, Qwen3ForCausalLM), ("l8", LlamaConfig, LlamaForCausalLM)]:
        net = model(config(**cfg)).eval()
        tok = Vocab()
        args = SimpleNamespace(seed=0, batch=12, model=typ)
        with torch.inference_mode():
            out = d.execute(net, tok, ip, args, [(1, 2), (2, 1)], nfit=2, ntest=8)
        assert out["token"].shape[1:] == (3, 8) and not out["null_mismatch"].any()
        assert out["src_logits"].shape == (7, 3, 8, 8)
        assert not any(layer._forward_hooks for layer in net.model.layers)
        for k in ("A", "C"):
            key = list(out["arms"]).index(f"L3_{k}")
            blank = list(out["arms"]).index("blank")
            assert np.allclose(out["logits"][key], out["logits"][blank], atol=1e-6)
        # Verify directional edit scoring and off-target rejection without writing output files.
        for arm, code in [("gold", "a"), ("gold_b", "b"), ("gold_edit", "c"), ("gold_sham", "a")]:
            i = list(out["arms"]).index(arm)
            out["token"][i] = out["book"][out["S"][np.arange(8), out[code]]]
        m, diffs = dr.score(out)
        stats = dr.pool([m])
        dr.DRAWS = 64
        effects = dr.paired([diffs])
        assert stats["gold"]["joint_edit"]["all"] == stats["gold"]["changed_key_joint"]["all"] == 1.
        assert effects["gold_edit", "gold_sham", "Sc"] == [1., 1., 1.]
        info = {0: dict(selected=out["selected"], cut=out["cut"], null=out["null_mismatch"])}
        assert len(dr.section(typ, [0], info, stats, effects, out["depths"])) > 20
        print("Tiny CPU smoke test passed", typ)


if __name__ == "__main__":
    test()
