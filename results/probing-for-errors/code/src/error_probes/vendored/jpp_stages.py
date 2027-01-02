# Vendored from J++ (jpp_lens)
# Source: scripts/jpp_cli.py @ d7efc0de372e20589e899188c0cfe8434acc63ec
# Licence: Apache-2.0 (c) Kola Ayonrinde, Jack Lindsey
# fit_router, fit_shard, merge_experts, fit_weights, evaluate copied verbatim, plus the small
# helpers and constants they call (check_distinct_router_ks, shard_prompt_slice,
# readout_runner). Stage CLI wiring is not vendored.
from __future__ import annotations

import dataclasses
import logging
import os
from collections.abc import Sequence

import pandas as pd
import torch as t

from jlens.protocol import LensModel
from lens_evals.readout_evals.readout_eval_items import ReadoutEvalItem
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_by_weighting
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens.config import LensConfig
from workspace_lens.fitting.condense_experts import (
    CondenseConfig,
    ExpertJacobians,
    ExpertWeighting,
    ExpertWeightingFitter,
)
from workspace_lens.fitting.expert_fitting import ExpertJacobianTrainer
from workspace_lens.fitting.relp_fitting import ExpertJacobianRelPTrainer
from workspace_lens.fitting.utils import (
    expert_checkpoint_filename,
    merge_expert_checkpoints,
)
from workspace_lens.lenses.base_lens import BaseLens
from workspace_lens.lenses.jacobian_lens import JacobianLens
from workspace_lens.routing.cluster import collect_valid_position_activations
from workspace_lens.routing.router import ActivationRouterCollection
from workspace_lens.utils import check_model_matches_config

logger = logging.getLogger(__name__)

RECIPE_MIN_KEPT_POSITIONS = 50
DEFAULT_PASS_KS = [1, 10]
RECIPE_READOUT_MAX_SEQ_LEN = 512  # eval prompt truncation (runner + recorder)
DEFAULT_MERGE_DEVICE = "cuda" if t.cuda.is_available() else "cpu"
DEFAULT_CONDENSE_CONFIG = CondenseConfig()


def shard_prompt_slice(num_prompts: int, num_shards: int, shard_idx: int) -> slice:
    """Contiguous, near-equal slices with the remainder spread over the first
    shards."""
    base_size, remainder = divmod(num_prompts, num_shards)
    start = shard_idx * base_size + min(shard_idx, remainder)
    return slice(start, start + base_size + (1 if shard_idx < remainder else 0))


### ITEMS


def readout_runner(
    model: LensModel, *, layers: Sequence[int], max_seq_len: int
) -> ReadoutEvalRunner:
    """A lens-less runner, for the item-level methods that read out no lens
    (:meth:`~lens_evals.readout_evals.readout_evals.ReadoutEvalRunner.scoreable_items` and
    :meth:`~lens_evals.readout_evals.readout_evals.ReadoutEvalRunner.record_residuals`); with no
    lens to take them from, ``layers`` is required."""
    return ReadoutEvalRunner(model, {}, layers=layers, max_seq_len=max_seq_len)




def fit_router(
    model: LensModel,
    prompts: Sequence[str],
    *,
    layers: Sequence[int],
    num_clusters: int,
    projection_dim: int,
    skip_first_n_positions: int,
    max_seq_len: int,
    seed: int = 0,
) -> ActivationRouterCollection:
    """Stage 1: one PCA + k-means router per layer, fitted on the source
    positions of ``prompts`` (the positions the fit will route)."""
    activations_L_dict_PN = collect_valid_position_activations(
        model,
        prompts,
        list(layers),
        skip_first_n_positions=skip_first_n_positions,
        max_seq_len=max_seq_len,
    )
    router = ActivationRouterCollection(num_clusters, projection_dim, seed=seed)
    router.fit(activations_L_dict_PN)
    return router




def check_distinct_router_ks(routers: Sequence[ActivationRouterCollection]) -> None:
    """Two routers with the same K would write the same ``experts_K<K>_checkpoint.pt``;
    checked before the model is loaded so a bad command line fails in seconds."""
    ks = [router.num_clusters for router in routers]
    if len(set(ks)) != len(ks):
        raise ValueError(
            f"routers must have distinct num_clusters (one checkpoint per K), got {ks}"
        )




def fit_shard(
    model: LensModel,
    prompts: Sequence[str],
    *,
    routers: Sequence[ActivationRouterCollection],
    shard_idx: int,
    num_shards: int,
    config: LensConfig,
) -> str:
    """Stage 2: fit shard ``shard_idx`` of ``num_shards`` (a contiguous slice of
    ``prompts``, :func:`shard_prompt_slice`) and return its checkpoint
    directory, ``<artifacts>/<date>/<config.checkpoint_name>/shard<i>of<n>/``.

    ``routers`` are the frozen per-layer :class:`ActivationRouterCollection`
    routers the shard buckets under, one per distinct K. Every router sees the same forward and
    backward passes (the trainer only changes the reduction over positions), so
    the passes are shared; only the per-K reduction, the CPU accumulation and the
    accumulators' CPU RAM scale with the sum of the Ks. The shard directory then
    holds one ``experts_K<K>_checkpoint.pt`` per router.
    Two routers with the same K would write the same file, so that is an error.

    The shard's config is ``config`` with the shard's ``checkpoint_name``; the
    trainer itself stamps the router geometry (K, projection dim) and the resolved
    LRP rules into the checkpoint
    (:meth:`~workspace_lens.fitting.expert_fitting.ExpertJacobianTrainer.write_checkpoint`),
    so shards fitted here merge with shards fitted through the trainers
    directly. The trainer is :class:`ExpertJacobianRelPTrainer` when
    ``config.lrp_mode`` is a RelP mode and the plain :class:`ExpertJacobianTrainer`
    otherwise. Every position enters with weight 1. The per-K checkpoint holds the
    shard's sufficient statistics.
    """
    if not 0 <= shard_idx < num_shards:
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    check_distinct_router_ks(routers)
    router_collections_K_dict = {router.num_clusters: router for router in routers}
    prompt_slice = shard_prompt_slice(len(prompts), num_shards, shard_idx)
    shard_prompts = list(prompts[prompt_slice])

    shard_config = dataclasses.replace(
        config, checkpoint_name=f"{config.checkpoint_name}/shard{shard_idx}of{num_shards}"
    )
    trainer_class = ExpertJacobianRelPTrainer if config.lrp_mode != "none" else ExpertJacobianTrainer
    trainer = trainer_class(
        shard_config,
        model,
        shard_prompts,
        router_collections_K_dict=router_collections_K_dict,
    )
    logger.info(
        "%s shard %d/%d: prompts [%d, %d) of %d, K=%s, checkpoints in %s",
        trainer_class.__name__,
        shard_idx,
        num_shards,
        prompt_slice.start,
        prompt_slice.stop,
        len(prompts),
        sorted(router_collections_K_dict),
        trainer.config.checkpoint_path,
    )
    trainer.fit()
    return trainer.config.checkpoint_path




def merge_experts(
    checkpoint_dirs: Sequence[str],
    *,
    num_clusters: int,
    min_kept_positions: int = RECIPE_MIN_KEPT_POSITIONS,
    checkpoint_name: str,
    device: str = DEFAULT_MERGE_DEVICE,
) -> ExpertJacobians:
    """Stage 3: sum the shards' sufficient statistics for one K (exact: every
    accumulator is a plain sum over disjoint prompt sets), then the per-expert
    means (:meth:`ExpertJacobians.from_sums`), with experts that kept fewer than
    ``min_kept_positions`` positions replaced by the layer's pooled Jacobian.
    The shards are streamed to ``device`` and summed there (the GPU when there
    is one; :meth:`ExpertJacobians.save` writes CPU tensors regardless). The
    merged config inherits shard 0's ``checkpoint_name`` (``<name>/shard0ofN``);
    ``checkpoint_name`` replaces it."""
    merged = merge_expert_checkpoints(
        [
            os.path.join(checkpoint_dir, expert_checkpoint_filename(num_clusters))
            for checkpoint_dir in checkpoint_dirs
        ],
        device=device,
    )
    experts_config = dataclasses.replace(merged.config, checkpoint_name=checkpoint_name)
    return ExpertJacobians.from_sums(
        merged.fit_sums, experts_config, min_kept_positions=min_kept_positions
    )




def fit_weights(
    model: LensModel,
    expert_jacobians: ExpertJacobians,
    items: Sequence[ReadoutEvalItem],
    *,
    layers: Sequence[int],
    excluded_token_ids: Sequence[int],
    cache_path: str | None,
    checkpoint_name: str,
    hf_model_name: str | None = None,
    max_seq_len: int = RECIPE_READOUT_MAX_SEQ_LEN,
    fitting_item_names: Sequence[str] | None = None,
    condense_config: CondenseConfig = DEFAULT_CONDENSE_CONFIG,
) -> tuple[ExpertWeighting, JacobianLens]:
    """Stage 4: :meth:`ReadoutEvalRunner.record_residuals` for ``items`` (loaded from
    ``cache_path`` when it exists; items with no single-token candidate are
    skipped by the recorder, so the fit sees the recorded items only) ->
    :meth:`ExpertWeightingFitter.fit` on them, or on the ``fitting_item_names``
    subset (the fitting split; a name the recorder did not keep is an error) ->
    :meth:`ExpertJacobians.combine` into the inference lens. Save the lens with
    ``dtype=t.float32`` and the weighting with :meth:`ExpertWeighting.save`.
    ``condense_config`` holds the search's hyperparameters.
    ``hf_model_name`` keys the residuals cache; required for models without
    an HF name (test models). ``layers`` must be among the experts' layers,
    checked up front so a wrong layer set fails before the recording pass (the
    stage's expensive step) rather than after it."""
    unknown_layers = sorted(set(layers) - set(expert_jacobians.layers))
    if unknown_layers:
        raise ValueError(
            f"layers {unknown_layers} are not among the experts' layers "
            f"{expert_jacobians.layers}"
        )
    runner = readout_runner(model, layers=layers, max_seq_len=max_seq_len)
    residuals = runner.record_residuals(
        items, cache_path=cache_path, hf_model_name=hf_model_name
    )
    fitter = ExpertWeightingFitter(
        model, expert_jacobians, residuals, excluded_token_ids=excluded_token_ids
    )
    weighting = fitter.fit(
        layers, item_names=fitting_item_names, condense_config=condense_config
    )
    lens = expert_jacobians.combine(weighting.weights_L_dict_E, checkpoint_name=checkpoint_name)
    return weighting, lens




def evaluate(
    model: LensModel,
    lenses: dict[str, BaseLens],
    items: Sequence[ReadoutEvalItem],
    *,
    layers: Sequence[int],
    excluded_token_ids: Sequence[int],
    ks: Sequence[int] = tuple(DEFAULT_PASS_KS),
    max_seq_len: int = RECIPE_READOUT_MAX_SEQ_LEN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 5: ``(ranks_df, pass_df)`` — :meth:`ReadoutEvalRunner.run`'s rank rows
    (``eval, lens, item, intermediate, layer, rank, n_candidates``) with
    ``excluded_token_ids`` forced out of every ranking (pass ``[]`` to rank the
    full vocabulary), and :func:`pass_at_k_by_weighting` over them: recall@k per
    eval and the ``macro`` row, per lens, k and weighting (``item`` and
    ``pair``). Scores only; no fitting. Every lens must have been fitted on
    ``model`` (:func:`~workspace_lens.utils.check_model_matches_config`)."""
    for lens in lenses.values():
        check_model_matches_config(model, lens.config)
    runner = ReadoutEvalRunner(
        model,
        lenses,
        layers=layers,
        max_seq_len=max_seq_len,
        excluded_token_ids=excluded_token_ids,
    )
    ranks_df = runner.run(items)
    return ranks_df, pass_at_k_by_weighting(ranks_df, ks)
