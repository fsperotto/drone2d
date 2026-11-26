import json
from collections import deque
from pathlib import Path
from shutil import copyfile


def export_training(target_dir: Path, checkpoint_path, model_name, episodes, config):
    """Save a final model and headless learning curves for a training run."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    target_dir.mkdir(parents=True, exist_ok=True)
    copyfile(checkpoint_path, target_dir / model_name)
    (target_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
    (target_dir / "learning_curves.json").write_text(
        json.dumps(episodes, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    figure = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    steps = [episode["step"] for episode in episodes]
    for axis, key, label in zip(axes, ("return", "length"), ("Episode return", "Episode length")):
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        if not episodes:
            axis.text(0.5, 0.5, "No completed episodes", transform=axis.transAxes, ha="center")
            continue

        values = [episode[key] for episode in episodes]
        recent = deque(maxlen=20)
        averages = []
        for value in values:
            recent.append(value)
            averages.append(sum(recent) / len(recent))
        axis.plot(steps, values, "o-", alpha=0.35, label="Episode")
        axis.plot(steps, averages, label="20-episode moving average")
        axis.legend()

    axes[-1].set_xlabel("Training timesteps")
    figure.savefig(target_dir / "learning_curves.png", dpi=140)
    print(f"Training artifacts saved to {target_dir.resolve()}")


def make_rollout_envs(env_fns, backend):
    """Keep the same autoreset and info format across rollout backends."""
    from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv
    from gymnasium.wrappers.vector import DictInfoToList

    if backend == "async":
        envs = AsyncVectorEnv(
            env_fns, context="spawn", autoreset_mode=AutoresetMode.SAME_STEP
        )
    else:
        envs = SyncVectorEnv(env_fns, autoreset_mode=AutoresetMode.SAME_STEP)
    return DictInfoToList(envs)
