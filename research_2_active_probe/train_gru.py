"""Long-running, resumable single-seed GRU-CVaR training entry point."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .model import Config, fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy, PPOTrainer
from .run_baseline_experiment import upper_cvar, write_csv
from .run_publication_experiment import (
    make_validator,
    run_detailed,
)


HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-seed", type=int, default=101)
    parser.add_argument("--risk-mode", default="quantile-replay",
                        choices=("scalar", "quantile", "quantile-replay"))
    parser.add_argument("--total-env-steps", type=int, default=1_000_000)
    parser.add_argument("--rollout-envs", type=int, default=64)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-episodes", type=int, default=16)
    parser.add_argument("--validate-every", type=int, default=25)
    parser.add_argument("--validation-windows", type=int, default=16)
    parser.add_argument("--max-validation-reject-rate", type=float, default=0.20)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--test-windows", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--risk-scale", type=float, default=10.0)
    parser.add_argument("--risk-target-cap", type=float, default=None)
    parser.add_argument("--risk-replay-weight", type=float, default=0.75)
    parser.add_argument("--risk-protocol", type=Path,
                        help="v4 publication protocol supplying a previously frozen calibration limit")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--output", type=Path,
        default=HERE / "results" / "diagnostics" / "seed101",
    )
    args = parser.parse_args(argv)
    if args.risk_protocol is None:
        parser.error("provide --risk-protocol from a v4 publication run, or use run_publication_experiment to train/calibrate matched baselines")
    protocol = json.loads(args.risk_protocol.read_text())
    if protocol.get("protocol_revision") != "p3-ru-tail-v4-2026-10-20":
        parser.error("--risk-protocol must use the v4 calibration protocol")
    if protocol["config"]["horizon"] != args.horizon:
        parser.error("horizon must match the frozen risk protocol")
    args.output.mkdir(parents=True, exist_ok=True)

    frozen = fit_research_1_interface()
    blocks = trace_blocks(args.horizon)
    train_start, train_end = blocks["train"]
    validation_start, validation_end = blocks["validation"]
    test_start, test_end = blocks["test"]
    base_cfg = Config(horizon=args.horizon, belief_samples=32,
                      workload="alibaba-trace", chance_epsilon=0.02,
                      cvar_limit=1.0, trace_block_start=train_start,
                      trace_block_end=train_end, trace_block_name="train",
                      trace_window_stride=args.horizon)
    risk_limit_seeds = list(range(args.validation_windows))
    validation_cfg = replace(base_cfg, trace_block_start=validation_start,
                             trace_block_end=validation_end,
                             trace_block_name="validation")
    risk_limit = float(protocol["risk_grid"]["selected_limit"])
    baseline_cvar = float(protocol["risk_grid"]["baseline_cvar"])
    cfg = replace(base_cfg, cvar_limit=risk_limit)
    validation_seeds = risk_limit_seeds[:args.validation_windows]
    validation_cfg = replace(validation_cfg, cvar_limit=risk_limit)
    test_cfg = replace(base_cfg, cvar_limit=risk_limit,
                       trace_block_start=test_start, trace_block_end=test_end,
                       trace_block_name="test")

    risk_options = {
        "scalar": dict(n_risk_quantiles=1, risk_quantile_weight=0.0,
                       risk_replay_capacity=0, risk_replay_episodes=0,
                       risk_replay_weight=0.0),
        "quantile": dict(n_risk_quantiles=16, risk_quantile_weight=0.15,
                         risk_replay_capacity=0, risk_replay_episodes=0,
                         risk_replay_weight=0.0),
        "quantile-replay": dict(n_risk_quantiles=16, risk_quantile_weight=0.15,
                                risk_replay_capacity=256, risk_replay_episodes=16,
                                risk_replay_weight=args.risk_replay_weight),
    }[args.risk_mode]
    trainer = PPOTrainer(
        cfg, frozen, recurrent=True, seed=args.model_seed + 5000,
        device=args.device, risk_constraint=True, risk_warmup=8,
        risk_multiplier_max=2.0, lambda_lr=0.001,
        risk_scale=args.risk_scale,
        risk_target_cap=args.risk_target_cap,
        **risk_options,
    )
    if args.resume is not None:
        trainer.restore(args.resume)
        print(f"Resumed {args.resume} at {trainer.total_env_steps} environment steps")

    history_path = args.output / "research_2_gru_long_training.csv"
    resume_path = args.output / "research_2_gru_resume.pt"

    def persist_history(row, active_trainer):
        if (active_trainer.update_count % args.checkpoint_every == 0
                or active_trainer.total_env_steps >= args.total_env_steps):
            write_csv(history_path, active_trainer.training_history)

    history = trainer.train(
        total_env_steps=args.total_env_steps,
        episodes_per_update=args.rollout_envs,
        epochs=args.ppo_epochs,
        minibatch_episodes=args.minibatch_episodes,
        validate_fn=make_validator(validation_cfg, frozen, validation_seeds,
                                   args.device, True, args.max_validation_reject_rate),
        validate_every=args.validate_every,
        checkpoint_path=resume_path,
        checkpoint_every=args.checkpoint_every,
        on_update=persist_history,
        restore_best=True,
    )
    write_csv(history_path, history)
    best_path = args.output / "research_2_gru_best.pt"
    trainer.save(best_path)

    test_seeds = list(range(args.test_windows))
    test_rows = []
    for seed in test_seeds:
        metrics, _ = run_detailed(
            LearnedPolicy(trainer.model, args.device),
            test_cfg, frozen, seed,
        )
        test_rows.append({"model_seed": args.model_seed,
                          "workload_seed": seed, **metrics})
    write_csv(args.output / "research_2_gru_long_test.csv", test_rows)
    var, risk = upper_cvar([row["V_ep"] for row in test_rows], test_cfg.cvar_alpha)
    summary = {
        "model_seed": args.model_seed,
        "risk_mode": args.risk_mode,
        "total_env_steps": trainer.total_env_steps,
        "total_episodes": trainer.total_episodes,
        "optimizer_steps": trainer.optimizer_steps,
        "best_update": trainer.best_update,
        "best_checkpoint": str(best_path),
        "resume_checkpoint": str(resume_path),
        "validation_no_probe_cvar": baseline_cvar,
        "cvar_limit": risk_limit,
        "trace_blocks": {name: {"start": start, "end": end}
                         for name, (start, end) in blocks.items()},
        "test_VaR": var,
        "test_CVaR": risk,
        "test_feasible": bool(risk <= risk_limit),
        "test_J0": float(np.mean([row["J0"] for row in test_rows])),
        "test_reject_rate": float(np.mean([row["reject_rate"] for row in test_rows])),
        "args": vars(args),
    }
    with (args.output / "research_2_gru_long_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
