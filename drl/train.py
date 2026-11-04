"""PPO baseline on Apple Silicon.

Usage:
    python train.py --env-id CartPole-v1 --total-timesteps 50000 --device cpu
    python train.py --env-id ALE/Pong-v5 --n-envs 8 --device mps --total-timesteps 200000

Notes for macOS:
- SubprocVecEnv uses `spawn` on macOS, so all env construction must sit behind
  the __main__ guard below. Do not move it to module level.
- For MLP policies on low-dim observations, `--device cpu` is usually FASTER than
  `--device mps`: the kernels are too small to amortize dispatch overhead.
  MPS only pays off for CNN policies on pixel observations.
"""

import argparse
import time
from pathlib import Path

import ale_py
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env, make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecFrameStack,
    VecVideoRecorder,
)

RUNS = Path(__file__).parent / "runs"

# ale-py >= 0.9 no longer auto-registers via entry points; this call is required.
gym.register_envs(ale_py)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="CartPole-v1")
    p.add_argument("--total-timesteps", type=int, default=50_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--record-video", action="store_true")
    return p.parse_args()


def resolve_device(name: str) -> str:
    if name == "mps" and not torch.backends.mps.is_available():
        print("[warn] MPS unavailable, falling back to cpu")
        return "cpu"
    return name


def build_envs(args: argparse.Namespace):
    """Returns (vec_env, policy). Atari gets the standard wrappers + framestack."""
    is_atari = args.env_id.startswith("ALE/")
    if is_atari:
        env = make_atari_env(
            args.env_id,
            n_envs=args.n_envs,
            seed=args.seed,
            vec_env_cls=SubprocVecEnv,
        )
        return VecFrameStack(env, n_stack=4), "CnnPolicy"
    env = make_vec_env(
        args.env_id,
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv if args.n_envs > 1 else None,
    )
    return env, "MlpPolicy"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    run_name = f"{args.env_id.replace('/', '-')}__ppo__{device}__{int(time.time())}"

    env, policy = build_envs(args)
    if args.record_video:
        env = VecVideoRecorder(
            env,
            str(RUNS / run_name / "videos"),
            record_video_trigger=lambda step: step % 25_000 == 0,
            video_length=1_000,
        )

    model = PPO(
        policy,
        env,
        device=device,
        seed=args.seed,
        verbose=1,
        tensorboard_log=str(RUNS / "tb"),
    )

    start = time.perf_counter()
    model.learn(total_timesteps=args.total_timesteps, tb_log_name=run_name)
    elapsed = time.perf_counter() - start

    model.save(RUNS / run_name / "model")
    mean_r, std_r = evaluate_policy(model, env, n_eval_episodes=10)
    env.close()

    print(f"\ndevice={device}  wall={elapsed:.1f}s  "
          f"sps={args.total_timesteps / elapsed:.0f}  "
          f"return={mean_r:.1f} +/- {std_r:.1f}")
    print(f"tensorboard --logdir {RUNS / 'tb'}")


if __name__ == "__main__":
    main()
