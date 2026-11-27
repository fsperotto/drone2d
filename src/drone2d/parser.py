from dataclasses import dataclass
import ast

def parse_env_kwargs(sys_argv):
    """
    Parses environment-specific arguments from the command-line arguments.

    This function extracts arguments that start with the "--env." prefix, converts their values to
    appropriate types (int, float, or string), and removes them from the argument list to avoid
    duplication when passing to other parsers.

    Args:
        sys_argv (list of str): The list of command-line arguments, typically sys.argv.

    Returns:
        tuple:
            - dict: A dictionary of parsed environment arguments with converted values.
            - list: The modified list of command-line arguments with parsed arguments removed.

    Notes:
        - If a value can be converted to an int, it is stored as an int.
        - If a value can be converted to a float, it is stored as a float.
        - Otherwise, the value remains a string.
        - If an argument is missing a value, a warning is printed, and the argument is ignored.
    """
    env_arg_prefix = "--env."
    env_kwargs = {}
    modified_sys_argv = []
    i = 0
    while i < len(sys_argv):
        arg = sys_argv[i]
        if arg.startswith(env_arg_prefix):
            arg_name = arg[len(env_arg_prefix):]
            if i + 1 < len(sys_argv):
                value_str = sys_argv[i + 1]  # Get the value as string

                try:
                    # Attempt to parse list, dict, tuple, string, number, boolean safely
                    value = ast.literal_eval(value_str)
                    env_kwargs[arg_name] = value
                except (ValueError, SyntaxError): # If parsing fails, treat as string
                    env_kwargs[arg_name] = value_str
                i += 2 # Increment i by 2 to skip both the argument and its value
            else:
                print(f"Warning: Argument '{arg}' is missing a value and will be ignored.")
                i += 1 # Increment i to skip the argument without value
        else:
            modified_sys_argv.append(arg)
            i += 1 # Increment i to the next argument

    return env_kwargs, modified_sys_argv




CONTINUOUS_TASKS = {
    "base": "Drone2D-v0",
    "hover": "Drone2D-hover-v0",
    "run": "Drone2D-run-v0",
    "target": "Drone2D-navigation-v0",
    "survive": "Drone2D-budget-v0",
    "survival": "Drone2D-v0",
    "navigation": "Drone2D-navigation-v0",
    "budget": "Drone2D-budget-v0",
    "delivery": "Drone2D-budget-package-v0",
}
DISCRETE_TASKS = {
    "survive": "Drone2D-budget-hierarchical-v0",
    "budget": "Drone2D-budget-hierarchical-v0",
    "delivery": "Drone2D-budget-package-hierarchical-v0",
}


@dataclass(kw_only=True)
class SceneOptions:
    fear: bool = False
    """Penalize flying toward a nearby airspace boundary in the run task."""
    fear_alpha: float | None = None
    """Time to the boundary in seconds at which fear starts. Defaults to 1.0."""
    fear_beta: float | None = None
    """Maximum fear penalty at the boundary. Defaults to 1.0."""
    max_episode_timesteps: int | None = None
    """Maximum steps before an episode is truncated."""
    continual: bool = False
    """Respawn objects after use and continue after reaching the target."""
    battery: bool = True
    """Enable battery usage and the charging station."""
    target: bool = True
    """Enable the target."""
    package: bool = True
    """Enable package pickup and delivery."""


def task_environment(env_id, task, tasks, default):
    """Resolve a CLI task alias while keeping existing environment IDs usable."""
    if task is not None:
        expected = tasks[task]
        if env_id is not None and env_id != expected:
            raise ValueError(f"--task {task} selects {expected}, which conflicts with --env-id {env_id}")
        return expected
    return env_id or tasks[default]


def scene_kwargs(args, kwargs, argv):
    is_drone_env = args.env_id in CONTINUOUS_TASKS.values() or args.env_id in DISCRETE_TASKS.values()
    episode_limit = args.max_episode_timesteps
    if episode_limit is not None:
        if episode_limit <= 0:
            raise ValueError("--max-episode-timesteps must be positive")
        kwargs["n_steps" if is_drone_env else "max_episode_steps"] = episode_limit
    if is_drone_env:
        for key in ("battery", "target", "package", "continual"):
            if f"--{key}" in argv or f"--no-{key}" in argv:
                kwargs[key] = getattr(args, key)
    fear_options = ("fear", "fear_alpha", "fear_beta")
    if "--fear" in argv or "--no-fear" in argv:
        kwargs["fear"] = args.fear
    for key in fear_options[1:]:
        value = getattr(args, key)
        if value is not None:
            kwargs[key] = value
    if args.env_id != CONTINUOUS_TASKS["run"] and any(key in kwargs for key in fear_options):
        raise ValueError("Fear options are only supported with --task run")
    return kwargs
