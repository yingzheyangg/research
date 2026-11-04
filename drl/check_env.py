"""Environment smoke test: verifies torch/MPS and every env family imports and steps."""

import ale_py
import gymnasium as gym
import torch

# ale-py >= 0.9 no longer auto-registers via entry points; this call is required.
gym.register_envs(ale_py)

ENVS = [
    ("CartPole-v1", "classic-control"),
    ("LunarLander-v3", "box2d"),
    ("HalfCheetah-v5", "mujoco"),
    ("ALE/Pong-v5", "atari"),
]


def main() -> None:
    print(f"torch          {torch.__version__}")
    print(f"mps available  {torch.backends.mps.is_available()}")
    print(f"mps built      {torch.backends.mps.is_built()}")
    print(f"gymnasium      {gym.__version__}\n")

    failed = []
    for env_id, family in ENVS:
        try:
            env = gym.make(env_id)
            obs, _ = env.reset(seed=0)
            env.step(env.action_space.sample())
            env.close()
            print(f"  ok    {family:18s} {env_id}  obs={tuple(obs.shape)}")
        except Exception as exc:  # noqa: BLE001 - smoke test reports, never raises
            failed.append(env_id)
            print(f"  FAIL  {family:18s} {env_id}  {type(exc).__name__}: {exc}")

    x = torch.randn(256, 256)
    (x.to("mps") @ x.to("mps")).sum().item() if torch.backends.mps.is_available() else None
    print("\n  ok    mps matmul" if torch.backends.mps.is_available() else "\n  skip  mps matmul")

    print("\nall envs ok" if not failed else f"\nfailed: {failed}")


if __name__ == "__main__":
    main()
