"""Pre-freeze check: does the model give the same residuals in two library versions? (pre-registration, section 11)

The old J-lens was fitted under transformers 5.13.1, this project runs 5.14.1. `dump` runs in each image and
stores, for eight texts that are in neither dataset, the output of the 12 blocks and the final logits; `compare`
needs both files and fails unless the block-24 outputs are the same bits. Uses torch and transformers only, so
that it also runs in the other project's image.

  dump --out FILE       compare FILE_A FILE_B
"""
import argparse
import json
import sys
from pathlib import Path

from error_probes import runtime
from error_probes.answers import INSTRUCTION

ROOT = runtime.ROOT
DEFAULT_LAYERS = ",".join(str(l) for l in range(0, 48, 4))


def texts(a, tok) -> list[tuple[str, list[int]]]:
    """Four fit prompts cut to 128 tokens and four smoke questions as chat prompts."""
    prompts = json.loads(Path(a.prompts_json).read_text(encoding="utf-8"))[:4]
    out = [(p, list(tok(p, truncation=True, max_length=128).input_ids)) for p in prompts]
    rows = [json.loads(line) for line in Path(a.questions).read_text(encoding="utf-8").split("\n") if line][:4]
    for r in rows:
        chat = tok.apply_chat_template([{"role": "user", "content": f"{r['question']} {INSTRUCTION}"}], tokenize=False,
                                       add_generation_prompt=True)
        out.append((chat, list(tok(chat, add_special_tokens=False).input_ids)))
    return out


def dump(a) -> None:
    import torch
    import transformers

    runtime.resolve(a)
    layers = runtime.parse_layers(a.layers)
    hf_model, tok = runtime.load_model(a)
    blocks = hf_model.model.language_model.layers
    got = {}

    def hook(l):
        def keep(_m, _i, out):
            got[l] = (out[0] if isinstance(out, tuple) else out)[0].detach().cpu().clone()
        return keep

    handles = [blocks[l].register_forward_hook(hook(l)) for l in layers]
    data = {"texts": [], "ids": [], "hidden": [], "logits": [], "layers": layers,
            "versions": {"transformers": transformers.__version__, "torch": str(torch.__version__)},
            "model_commit": a.model_commit, "code_commit": runtime.code_commit()}
    for text, ids in texts(a, tok):
        with torch.no_grad():
            logits = hf_model(input_ids=torch.tensor([ids], device=a.device), use_cache=False).logits[0]
        data["texts"].append(text)
        data["ids"].append(ids)
        data["hidden"].append(dict(got))
        data["logits"].append(logits.cpu())
    for h in handles:
        h.remove()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, a.out)
    print(f"{len(data['texts'])} texts, layers {layers}, {data['versions']} -> {a.out}")


def compare(a) -> None:
    import torch

    x, y = (torch.load(p, map_location="cpu", weights_only=True) for p in (a.a, a.b))
    print(f"A: {x['versions']}, model {x['model_commit']}\nB: {y['versions']}, model {y['model_commit']}")
    if x["texts"] != y["texts"] or x["ids"] != y["ids"] or x["layers"] != y["layers"] or x["model_commit"] != y["model_commit"]:
        sys.exit("not the same texts, tokens, layers or model in the two files")
    same = {}
    for l in x["layers"]:
        pairs = [(p[l], q[l]) for p, q in zip(x["hidden"], y["hidden"])]
        same[l] = all(torch.equal(p, q) for p, q in pairs)
        worst = max((p.float() - q.float()).abs().max().item() for p, q in pairs)
        size = max(p.float().abs().max().item() for p, _ in pairs)
        print(f"layer {l}: " + ("identical" if same[l] else f"largest difference {worst:.3g} (largest value {size:.3g})"))
    pairs = list(zip(x["logits"], y["logits"]))
    changed = sum(int((p.argmax(-1) != q.argmax(-1)).sum()) for p, q in pairs) / sum(len(p) for p, _ in pairs)
    print("logits: " + ("identical" if all(torch.equal(p, q) for p, q in pairs) else "different")
          + f"; top token changed at {changed:.2%} of positions")
    if not same[a.layer]:
        sys.exit(f"layer {a.layer} differs: stop and report before anything else runs")
    print(f"PASS: layer {a.layer} is the same bits in both")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("dump")
    runtime.add_common_args(d)
    d.add_argument("--layers", default=DEFAULT_LAYERS)
    d.add_argument("--prompts-json", default=ROOT / "data/frozen/fit_prompts.json", type=Path)
    d.add_argument("--questions", default=ROOT / "data/smoke/questions.jsonl", type=Path)
    d.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--layer", type=int, default=24)
    a = ap.parse_args()
    dump(a) if a.mode == "dump" else compare(a)


if __name__ == "__main__":
    main()
