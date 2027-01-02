import torch
from workspace_lens.config import LensConfig
from workspace_lens.fitting.condense_experts import ExpertJacobians
from workspace_lens.lrp import lrp
from workspace_lens.lrp.lrp import apply_lrp_rules_for_mode

from error_probes.jpp_patch import register_gemma4_unified
from error_probes.lens_model import real_path_lens_model
from error_probes.vendored.jpp_stages import fit_router, fit_shard, merge_experts
from tests.fixtures.tiny import tiny_gemma4_unified, tiny_tokenizer

PROMPTS = ["the quick brown fox jumps over the lazy dog near the river bank today and tomorrow ."] * 2 + [
    "paris is the capital of france and berlin is the capital of germany as everyone knows well ."
] * 2


def test_registration_is_idempotent():
    register_gemma4_unified()
    register_gemma4_unified()
    assert lrp._KNOWN_GATED_MLPS.count("Gemma4UnifiedTextMLP") == 1
    assert lrp._RMSNORM_LRP_FORWARDS["Gemma4UnifiedRMSNorm"] is lrp._gemma4_rmsnorm_lrp_forward


def test_rlens_rules_patch_every_unified_norm_and_mlp():
    register_gemma4_unified()
    m = tiny_gemma4_unified()
    ids = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        before = m.model(input_ids=ids, use_cache=False).last_hidden_state
    with apply_lrp_rules_for_mode(m, "rlens") as report:
        with torch.no_grad():
            after = m.model(input_ids=ids, use_cache=False).last_hidden_state
        assert report is not None
        mlps = [n for n in report.mlp_rule if "layers." in n]
        norms = [n for n in report.ln_rule if "layers." in n]
        for layer in range(4):
            assert any(f"layers.{layer}." in n for n in mlps), (layer, report.mlp_rule)
            assert any(f"layers.{layer}." in n for n in norms), (layer, report.ln_rule)
    assert torch.allclose(before, after, atol=1e-5)


def test_router_shard_merge_run_on_real_path_tiny_model(tmp_path):
    register_gemma4_unified()
    lm = real_path_lens_model(tiny_gemma4_unified(), tiny_tokenizer())
    router = fit_router(
        lm, PROMPTS, layers=[0, 2], num_clusters=2, projection_dim=4,
        skip_first_n_positions=2, max_seq_len=24, seed=0,
    )
    conf = LensConfig(
        hf_model_name="tiny", checkpoint_name="t", artifacts_base_dir=str(tmp_path),
        source_layers=[0, 2], max_seq_len=24, skip_first_n_positions=2, lrp_mode="rlens",
        jacobian_rows_per_pass=16, checkpoint_every_n_prompts=None,
    )
    shard = fit_shard(lm, PROMPTS, routers=[router], shard_idx=0, num_shards=1, config=conf)
    experts = merge_experts(
        [shard], num_clusters=2, min_kept_positions=1, checkpoint_name="merged", device="cpu"
    )
    assert experts.layers == [0, 2]
    for layer in (0, 2):
        assert experts.experts_L_dict_EFN[layer].shape == (2, 64, 64)
    out = tmp_path / "experts.pt"
    experts.save(str(out))
    assert out.exists()
    loaded = ExpertJacobians.load(str(out))
    assert loaded.layers == [0, 2]
    assert loaded.experts_L_dict_EFN[2].shape == (2, 64, 64)


def test_fit_router_and_shard_forward_through_the_multimodal_base(tmp_path):
    """M7: the vendored stages reach the text decoder only from inside hf_model.model(...), never by
    calling hf_model.model.language_model(...) directly."""
    register_gemma4_unified()
    m = tiny_gemma4_unified()
    lm = real_path_lens_model(m, tiny_tokenizer())
    depth, calls = [0], []

    def base_pre(mod, args, kwargs):
        depth[0] += 1
        calls.append("base")

    def base_post(mod, args, kwargs, out):
        depth[0] -= 1

    def text_pre(mod, args, kwargs):
        calls.append("text" if depth[0] > 0 else "text-direct")

    hooks = [m.model.register_forward_pre_hook(base_pre, with_kwargs=True),
             m.model.register_forward_hook(base_post, with_kwargs=True),
             m.model.language_model.register_forward_pre_hook(text_pre, with_kwargs=True)]
    try:
        router = fit_router(lm, PROMPTS, layers=[0, 2], num_clusters=2, projection_dim=4,
                            skip_first_n_positions=2, max_seq_len=24, seed=0)
        n_router = len(calls)
        conf = LensConfig(hf_model_name="tiny", checkpoint_name="spy", artifacts_base_dir=str(tmp_path),
                          source_layers=[0, 2], max_seq_len=24, skip_first_n_positions=2, lrp_mode="rlens",
                          jacobian_rows_per_pass=16, checkpoint_every_n_prompts=None)
        fit_shard(lm, PROMPTS, routers=[router], shard_idx=0, num_shards=1, config=conf)
        fit_calls = list(calls)
        with torch.no_grad():  # control: a direct call to the text decoder is what the spy catches
            m.model.language_model(input_ids=torch.tensor([[1, 5, 6]]), use_cache=False)
        assert calls[len(fit_calls):] == ["text-direct"]
    finally:
        for h in hooks:
            h.remove()
    calls = fit_calls
    assert "text-direct" not in calls
    assert calls[:n_router].count("base") >= len(PROMPTS) and calls[n_router:].count("base") >= len(PROMPTS)
    assert calls.count("text") == calls.count("base")
