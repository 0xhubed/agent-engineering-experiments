import torch

from error_probes.lens_model import FORWARD_PATH, real_path_lens_model
from tests.fixtures.tiny import tiny_gemma4_unified, tiny_tokenizer


def test_real_path_forward_is_base_model():
    m = tiny_gemma4_unified()
    lm = real_path_lens_model(m, tiny_tokenizer())
    ids = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        got = lm.forward(ids).last_hidden_state
        want = m.model(input_ids=ids, use_cache=False).last_hidden_state
    assert torch.equal(got, want)
    assert lm.n_layers == 4 and lm.d_model == 64
    assert FORWARD_PATH.startswith("real-path-1")
