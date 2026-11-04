"""Independent holdout confirmation for the probe budget selected exploratorily."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .environment import ActiveProbeEnv
from .run_baseline_experiment import write_csv
from .model import Config, fit_research_1_interface
from .ppo import ActorCritic, LearnedPolicy, pointer_spec
from .run_publication_experiment import run_detailed


HERE = Path(__file__).resolve().parent


def load_model(path, cfg, frozen, device):
    env = ActiveProbeEnv(cfg, frozen, seed=1)
    model = ActorCritic(env.observation_size, cfg.action_count,
                        cfg.probe_action_count, recurrent=True,
                        pointer=pointer_spec(cfg, env)).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "results" / "publication")
    parser.add_argument("--windows", type=int, default=40)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args(argv)

    protocol = json.loads(
        (args.input / "research_2_protocol.json").read_text(encoding="utf-8")
    )
    cfg = Config(**protocol["config"])
    cfg4 = replace(cfg, probe_budget=4)
    cfg0 = replace(cfg, probe_budget=0)
    frozen = fit_research_1_interface()
    seeds = [910000 + i for i in range(args.windows)]
    rows, tasks = [], []

    for model_seed in protocol["model_seeds"]:
        model = load_model(args.input / f"research_2_gru_cvar_seed{model_seed}.pt",
                           cfg4, frozen, args.device)
        methods = [
            ("Proposed-budget4", cfg4, {}, False, False, False),
            ("No-probe", cfg0, {}, True, False, False),
            ("Random-probe-budget4", cfg4, {}, False, True, False),
            ("No-chance-budget4", cfg4, {"chance": False}, False, False, False),
            ("Symmetric-budget4", cfg4, {"asymmetric": False}, False, False, False),
        ]
        for workload_seed in seeds:
            for method, run_cfg, env_kwargs, disable, random_probe, force_voi in methods:
                metrics, task_records = run_detailed(
                    LearnedPolicy(model, args.device, force_voi=force_voi),
                    run_cfg,
                    frozen,
                    workload_seed,
                    env_kwargs=env_kwargs,
                    disable_probe=disable,
                    random_probe=random_probe,
                )
                base = {"method": method, "model_seed": model_seed,
                        "workload_seed": workload_seed}
                rows.append({**base, **metrics})
                tasks.extend({**base, **task} for task in task_records)

    write_csv(args.input / "research_2_confirmation_budget4.csv", rows)
    write_csv(args.input / "research_2_confirmation_budget4_tasks.csv", tasks)
    print(f"confirmation rows={len(rows)}, task rows={len(tasks)}")


if __name__ == "__main__":
    main()
