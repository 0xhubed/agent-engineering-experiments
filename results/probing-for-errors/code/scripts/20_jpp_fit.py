"""J++ fit stages (spec section 7): router, shard, merge, on the real-path lens model.

The fit runs before capture (R26): it uses no outcome data of this experiment (fit prompts only),
and capture (14_capture.py) then runs once with both lenses. Order: router -> shard(s) -> merge ->
21_jpp_weights.py (combines the experts into one lens; capture refuses experts.pt) -> 14_capture.py --jlens ... --jpp-lens ....

Drives the vendored J++ stages (`vendored/jpp_stages.py`) on `real_path_lens_model` after
`register_gemma4_unified()`. Layer l is the output of block l (J++'s ActivationRecorder; the same
residual `capture.py` reads). Refuses to run unless the installed jpp-lens distribution was built
from the pinned commit (its direct_url.json). Each stage writes `stamp.json` beside its output with
the J++ commit, this code's commit, FORWARD_PATH, the model, the requested revision and the resolved model commit, the
layers and the stage arguments; a resolved commit that differs from a requested commit revision is
refused.

  router: <out>/router.pt          (forwards only)
  shard:  <out>/<date>/<name>/shard<i>of<n>/ (R-lens backward passes; its path is printed last)
  merge:  <out>/experts.pt         (CPU; no model)

`--dry-run` (router, shard) tokenizes the prompts as the fit will (`lm.encode`: BOS, truncation to
--max-seq-len) and prints counts, kept positions and the memory estimates; it loads no weights.
"""
import argparse
import dataclasses
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from error_probes import runtime
from error_probes.lens_model import FORWARD_PATH

JPP_COMMIT = runtime.JPP_COMMIT
DEFAULT_LAYERS = ",".join(str(l) for l in range(0, 48, 4))


def write_stamp(directory: Path, a, **extra) -> None:
    import torch
    import transformers

    directory.mkdir(parents=True, exist_ok=True)
    stamp = {"stage": a.stage, "jpp_commit": runtime.installed_jpp_commit(), "code_commit": runtime.code_commit(), "forward_path": FORWARD_PATH,
             "model_id": a.model, "revision": a.revision, "model_commit": getattr(a, "model_commit", None),
             "dtype": a.dtype, "layers": a.layers,
             "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
             "transformers": transformers.__version__, "torch": torch.__version__, "python": platform.python_version(),
             "created_at": runtime.now(), **extra}
    (directory / "stamp.json").write_text(json.dumps(stamp, indent=2, sort_keys=True, default=str) + "\n",
                                          encoding="utf-8")


def load_prompts(a) -> list[str]:
    prompts = json.loads(Path(a.prompts_json).read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
        sys.exit(f"{a.prompts_json}: expected a JSON list of strings")
    return prompts[: a.num_prompts]


SHARD_SETTINGS = ("num_shards", "max_seq_len", "skip_first_n_positions", "lrp_mode", "target_offset")


def check_shards(dirs) -> int:
    """Every shard of one fit exactly once, each finished, all with the same settings; -> the prompts they hold.
    A shard writes checkpoints as it goes and its stamp only at the end, and a restarted one starts over in a
    folder named after the day, so a glob can pick up an attempt that died."""
    if dead := [str(d) for d in dirs if not (Path(d) / "stamp.json").is_file()]:
        sys.exit(f"no stamp.json, so this shard did not finish: {', '.join(dead)}; move the folder away and fit the shard again")
    stamps = [json.loads((Path(d) / "stamp.json").read_text(encoding="utf-8")) for d in dirs]
    settings = {json.dumps([s["num_prompts"], s["layers"], s["model_commit"], s["inputs_sha256"],
                            *(s["args"][k] for k in SHARD_SETTINGS)]) for s in stamps}
    if len(settings) != 1:
        sys.exit(f"the shards were fitted with different settings: {sorted(settings)}")
    got = sorted(s["args"]["shard_idx"] for s in stamps)
    n = stamps[0]["args"]["num_shards"]
    if twice := sorted({i for i in got if got.count(i) > 1}):
        sys.exit(f"shard {', '.join(map(str, twice))} of {n} is given twice: {', '.join(map(str, dirs))}")
    if missing := sorted(set(range(n)) - set(got)):
        sys.exit(f"shards missing: {', '.join(map(str, missing))} of {n}")
    return stamps[0]["num_prompts"]


def dry_run(a, prompts) -> None:
    tok = runtime.load_tokenizer(a)
    if getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True  # what HFLensModel(force_bos=True) does
    lens = [len(tok(p, truncation=True, max_length=a.max_seq_len).input_ids) for p in prompts]
    kept = [max(0, n - a.skip_first_n_positions) for n in lens]
    n_layers, d = runtime.model_dims(a)
    bad = [l for l in a.layers if not 0 <= l < n_layers]
    if bad:
        sys.exit(f"layers {bad} out of range for a {n_layers}-layer model")
    L = len(a.layers)
    print(f"dry run ({a.model}, stage {a.stage}): {len(prompts)} prompts; tokens after truncation to "
          f"{a.max_seq_len}: min {min(lens)}, max {max(lens)}, mean {sum(lens) / len(lens):.1f}; "
          f"kept positions (after skipping {a.skip_first_n_positions}) {sum(kept)}, "
          f"{sum(k == 0 for k in kept)} prompts with none")
    act = sum(kept) * L * d * 2
    print(f"storage estimate (router activations held for the fit): {len(prompts)} prompts x {sum(kept) / len(kept):.1f} "
          f"mean kept tokens x layers {L} x d_model {d} x 2 bytes = {act / 1e9:.3f} GB")
    disk = act  # conservative: as if the router activations were written out
    if a.stage == "shard":
        k = a.num_clusters or 8
        disk = d * d * L * k * 4
        print(f"shard accumulators (also written as shard checkpoints): d_model^2 {d}^2 x layers {L} x clusters {k} "
              f"x 4 bytes = {disk / 1e9:.2f} GB CPU")
    for line in runtime.disk_lines(a.out, disk):
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runtime.add_common_args(ap)
    ap.add_argument("--stage", required=True, choices=("router", "shard", "merge"))
    ap.add_argument("--layers", default=DEFAULT_LAYERS, help="comma-separated block indices (default 0,4,...,44)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompts-json", help="router/shard: JSON list of fit prompts (saved and pinned)")
    ap.add_argument("--num-prompts", type=int, default=None, help="first N prompts (router: default all; shard: required)")
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--skip-first-n-positions", type=int, default=16)
    ap.add_argument("--num-clusters", type=int, default=None, help="router/merge: K (default 8)")
    ap.add_argument("--projection-dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--router", nargs="+", help="shard: router .pt file(s), distinct K each")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--lrp-mode", default="rlens")
    ap.add_argument("--target-offset", type=int, default=-1, help="relative_end_transport_layer (-1: last block)")
    ap.add_argument("--jacobian-rows-per-pass", type=int, default=16)
    ap.add_argument("--checkpoint-every-n-prompts", type=int, default=4)
    ap.add_argument("--checkpoint-name", default="error_probes_jpp")
    ap.add_argument("--shard-dirs", nargs="+", help="merge: shard checkpoint directories")
    ap.add_argument("--min-kept-positions", type=int, default=50)
    ap.add_argument("--merge-device", default=None, help="merge: device to sum on (default cuda if available)")
    a = ap.parse_args()
    runtime.check_jpp_commit()
    runtime.resolve(a)
    a.layers = runtime.parse_layers(a.layers)

    if a.stage == "merge":
        if not a.shard_dirs:
            sys.exit("--shard-dirs is required for merge")
        if a.dry_run:
            missing = [d for d in a.shard_dirs if not Path(d).is_dir()]
            print(f"dry run (merge): {len(a.shard_dirs)} shard dirs, {len(missing)} missing {missing}")
            return
        from error_probes.vendored.jpp_stages import DEFAULT_MERGE_DEVICE, merge_experts

        num_prompts = check_shards(a.shard_dirs)
        experts = merge_experts(a.shard_dirs, num_clusters=a.num_clusters or 8,
                                min_kept_positions=a.min_kept_positions, checkpoint_name=a.checkpoint_name,
                                device=a.merge_device or DEFAULT_MERGE_DEVICE)
        if experts.layers != a.layers:
            sys.exit(f"merged layers {experts.layers} != --layers {a.layers}")
        if (merged := experts.config.num_prompts_trained_on) != num_prompts:
            sys.exit(f"the shard checkpoints hold {merged} prompts, not {num_prompts}")
        a.out.mkdir(parents=True, exist_ok=True)
        experts.save(str(a.out / "experts.pt"))
        fallback = {str(l): m.nonzero().flatten().tolist() for l, m in experts.fallback_L_dict_Bool_E.items()}
        write_stamp(a.out, a, num_prompts_trained_on=experts.config.num_prompts_trained_on, fallback_experts=fallback)
        print(f"experts (K={experts.num_experts}, layers {experts.layers}; {len(a.shard_dirs)} shards, {merged} prompts) -> {a.out / 'experts.pt'}")
        return

    if not a.prompts_json:
        sys.exit("--prompts-json is required for router and shard")
    if a.stage == "shard" and a.num_prompts is None:
        sys.exit("--num-prompts is required for shard: the file holds the 1,000 router prompts, the fit uses the first 64")
    prompts = load_prompts(a)
    if a.dry_run:
        dry_run(a, prompts)
        return

    from error_probes.jpp_patch import register_gemma4_unified
    from error_probes.lens_model import real_path_lens_model

    register_gemma4_unified()
    hf_model, tok = runtime.load_model(a)
    lm = real_path_lens_model(hf_model, tok)
    if a.stage == "router":
        from error_probes.vendored.jpp_stages import fit_router

        router = fit_router(lm, prompts, layers=a.layers, num_clusters=a.num_clusters or 8,
                            projection_dim=a.projection_dim, skip_first_n_positions=a.skip_first_n_positions,
                            max_seq_len=a.max_seq_len, seed=a.seed)
        a.out.mkdir(parents=True, exist_ok=True)
        router.save(str(a.out / "router.pt"))
        write_stamp(a.out, a, num_prompts=len(prompts))
        print(f"router (K={router.num_clusters}) -> {a.out / 'router.pt'}")
        return

    from workspace_lens.config import LensConfig
    from workspace_lens.routing.router import ActivationRouterCollection
    from error_probes.vendored.jpp_stages import fit_shard

    if not a.router:
        sys.exit("--router is required for shard")
    routers = [ActivationRouterCollection.load(str(p)) for p in a.router]
    conf = LensConfig(hf_model_name=a.model, checkpoint_name=a.checkpoint_name, artifacts_base_dir=str(a.out),
                      source_layers=a.layers, relative_end_transport_layer=a.target_offset,
                      jacobian_rows_per_pass=a.jacobian_rows_per_pass, max_seq_len=a.max_seq_len,
                      skip_first_n_positions=a.skip_first_n_positions,
                      checkpoint_every_n_prompts=a.checkpoint_every_n_prompts, lrp_mode=a.lrp_mode)
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    shard_dir = Path(fit_shard(lm, prompts, routers=routers, shard_idx=a.shard_idx, num_shards=a.num_shards,
                               config=conf))
    write_stamp(shard_dir, a, num_prompts=len(prompts),
                inputs_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (a.prompts_json, *a.router)],
                seconds_fit=round(time.time() - t0, 1),
                peak_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None, config=dataclasses.asdict(conf))
    print(shard_dir)


if __name__ == "__main__":
    main()
