import os
import sys
import random
import time
from pathlib import Path
from typing import Annotated, Literal
from dataclasses import dataclass
from typing import Callable

import gymnasium as gym
from gymnasium.wrappers.vector import DictInfoToList
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

import drone2d.environments
from drone2d.nn import AgentContinuous as Agent
from drone2d.nn import load_drone_checkpoint
from drone2d.parser import CONTINUOUS_TASKS, SceneOptions, parse_env_kwargs, scene_kwargs, task_environment
from drone2d.training import export_training, make_rollout_envs


@dataclass
class Args(SceneOptions):
    fear_decay: bool = False
    """With --task run --fear, decay alpha and beta linearly over training."""
    target_dir: Path | None = None
    """Directory for the final model, episode JSON, training configuration, and learning curve PNG."""
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str | None = None
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str | None = None  # Gymnasium environment ID
    task: Literal["base", "hover", "run", "target", "survive", "delivery", "survival", "navigation", "budget"] | None = None  # Drone reward task
    pretrained_env_id: str | None = None
    """the id of the environment the pretrained model was trained on. Defaults to env_id if None"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    vector_backend: Literal["sync", "async"] = "sync"
    """Step environments in one process or use one subprocess per environment."""
    num_envs: int = 1
    """the number of parallel game environments"""
    num_batch_env_steps: Annotated[int, tyro.conf.arg(aliases=("--num-steps",))] = 512
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 32
    """the number of mini-batches"""
    update_epochs: int = 2
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the threshold for clipping rewards"""
    pretrained_model_path: str | None = None # Path to the pretrained model
    """path to pretrained model to load and extend"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

    episode_log_interval: int = 50
    """Number of episodes to accumulate before logging episode statistics."""


def make_env(env_id, idx, capture_video, run_name, gamma, env_kwargs):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array", **env_kwargs)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id, **env_kwargs)
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=1)
        env = gym.wrappers.ClipAction(env)
        return env

    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def evaluate(
    model_path: str,
    make_env: Callable,
    env_id: str,
    eval_episodes: int,
    run_name: str,
    Model: torch.nn.Module,
    device: torch.device = torch.device("cpu"),
    capture_video: bool = True,
    gamma: float = 0.99,
    env_kwargs: dict | None = None,
):
    envs = DictInfoToList(gym.vector.SyncVectorEnv(
        [make_env(env_id, 0, capture_video, run_name, gamma, env_kwargs or {})],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    ))
    agent = Model(envs).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    load_drone_checkpoint(agent, checkpoint.get("model_state_dict", checkpoint))
    agent.eval()

    obs, _ = envs.reset()
    episodic_returns = []
    while len(episodic_returns) < eval_episodes:
        with torch.no_grad():
            actions, _, _, _ = agent.get_action_and_value(torch.Tensor(obs).to(device))
        obs, _, _, _, infos = envs.step(actions.cpu().numpy())
        episode = infos[0].get("final_info", {}).get("episode")
        if episode is not None:
            print(f"eval_episode={len(episodic_returns)}, episodic_return={episode['r']}")
            episodic_returns.append(episode["r"])

    envs.close()
    return episodic_returns


if __name__ == "__main__":
    env_kwargs, remaining_argv = parse_env_kwargs(sys.argv[1:])
    args = tyro.cli(Args, args=remaining_argv)
    try:
        args.env_id = task_environment(args.env_id, args.task, CONTINUOUS_TASKS, "survival")
        args.env_kwargs = scene_kwargs(args, env_kwargs, remaining_argv)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    args.batch_size = int(args.num_envs * args.num_batch_env_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    if args.fear_decay:
        if args.env_id != CONTINUOUS_TASKS["run"] or not args.env_kwargs.get("fear"):
            raise SystemExit("--fear-decay requires --task run --fear")
        if args.num_iterations == 0:
            raise SystemExit("--fear-decay requires at least one full PPO rollout")
        args.env_kwargs["fear_decay_steps"] = args.num_iterations * args.num_batch_env_steps
    print("Env Kwargs:", args.env_kwargs)

    run_name = f"{args.env_id}/{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = make_rollout_envs(
        [make_env(args.env_id, i, args.capture_video, run_name, args.gamma, args.env_kwargs) for i in range(args.num_envs)],
        args.vector_backend,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    agent = Agent(envs).to(device)
    if args.pretrained_model_path:
        checkpoint = torch.load(args.pretrained_model_path, map_location=device)
        load_drone_checkpoint(agent, checkpoint.get("model_state_dict", checkpoint))
        print(f"Loaded pretrained model from: {args.pretrained_model_path}")

    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_batch_env_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_batch_env_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_batch_env_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_batch_env_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_batch_env_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_batch_env_steps, args.num_envs)).to(device)

    # Create checkpoint directory
    checkpoint_dir = f"runs/{run_name}/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_interval = args.total_timesteps // 10  # Save every 10% of total steps
    next_checkpoint_step = checkpoint_interval

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    progress_start = time.monotonic()
    next_progress_time = progress_start + 5
    planned_steps = args.num_iterations * args.batch_size
    next_obs, reset_infos = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    # Add episode logging accumulators
    training_episodes = []
    episode_returns = []
    episode_lengths = []
    episode_stats = {key: [] for info in reset_infos for key in info if not key.startswith('_')}


    print(f"Training {args.env_id} on {device} with {args.num_envs} {args.vector_backend} env(s) for {planned_steps:,} rollout steps", flush=True)
    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(args.num_batch_env_steps):
            global_step += args.num_envs
            now = time.monotonic()
            if now >= next_progress_time:
                steps_per_second = global_step / (now - progress_start)
                print(
                    f"Progress: {global_step:,}/{planned_steps:,} steps "
                    f"({global_step / planned_steps:.1%}), {steps_per_second:,.0f} steps/s",
                    flush=True,
                )
                next_progress_time = now + 5
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            # Determine done status using termination and truncation flags
            current_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(current_done, dtype=torch.float32, device=device)

            # Bootstrap time limits from the final observation before autoreset.
            time_limits = np.flatnonzero(truncations & ~terminations)
            if time_limits.size:
                final_obs = np.stack([infos[idx]["final_obs"] for idx in time_limits])
                with torch.no_grad():
                    final_values = agent.get_value(
                        torch.as_tensor(final_obs, dtype=torch.float32, device=device)
                    ).flatten()
                rewards[step, time_limits] += args.gamma * final_values

            for idx in np.flatnonzero(current_done):
                info = infos[idx]["final_info"]
                episode = info.get("episode")
                if episode is None:
                    continue
                if args.target_dir is not None:
                    training_episodes.append({
                        "step": global_step,
                        "return": float(episode["r"]),
                        "length": int(episode["l"]),
                    })
                episode_returns.append(episode["r"])
                episode_lengths.append(episode["l"])
                for key, samples in episode_stats.items():
                    samples.append(info.get(key, 0))

                if len(episode_returns) >= args.episode_log_interval:
                    writer.add_scalar("charts/episodic_return", np.mean(episode_returns), global_step)
                    writer.add_scalar("charts/episodic_length", np.mean(episode_lengths), global_step)
                    episode_returns.clear()
                    episode_lengths.clear()
                    for key, samples in episode_stats.items():
                        writer.add_scalar(f"charts/{key}", np.mean(samples), global_step)
                        samples.clear()

            # Save checkpoint if we've reached the interval
            if global_step >= next_checkpoint_step:
                checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{global_step}.pt")
                torch.save({
                    'global_step': global_step,
                    'model_state_dict': agent.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, checkpoint_path)
                next_checkpoint_step += checkpoint_interval
                print(f"Saved checkpoint at step {global_step}")

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_batch_env_steps)):
                if t == args.num_batch_env_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    if args.target_dir is not None:
        config = {**vars(args), "device": str(device)}
        if args.env_id in CONTINUOUS_TASKS.values():
            config["env_kwargs"] = args.env_kwargs.copy()
            for option in ("battery", "target", "package", "continual"):
                attr = option if option == "continual" else f"{option}_enabled"
                config["env_kwargs"][option] = envs.unwrapped.get_attr(attr)[0]
            if args.env_id == CONTINUOUS_TASKS["run"]:
                for option in ("fear", "fear_alpha", "fear_beta"):
                    config["env_kwargs"][option] = envs.unwrapped.get_attr(option)[0]

    envs.close()
    writer.close()

    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{global_step}.pt")
    torch.save({
        'global_step': global_step,
        'model_state_dict': agent.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)

    if args.target_dir is not None:
        export_training(args.target_dir, checkpoint_path, "worker.pt", training_episodes, config)

    print(f"Training complete: {global_step:,} steps", flush=True)
