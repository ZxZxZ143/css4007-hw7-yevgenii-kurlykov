"""CLI for required experiments and labeled extensions; no work at import time."""

import argparse
import importlib.metadata
import platform
from pathlib import Path

from .blackjack_env import play_run, episode_metrics
from .blackjack_policies import threshold_action
from .experiment_io import write_json, read_json, digest
from .fixed_experiments import fit_fixed
from .q_experiments import train_q, frozen_evaluate, load_q

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 22, 33)


def run_config(experiment, policy, seed, games, reward_scheme="standard", epsilon=None):
    return dict(experiment=experiment, policy=policy, seed=seed, games=games,
                reward_scheme=reward_scheme, epsilon=epsilon, gamma=1.0, alpha=.1,
                action_limit=100, environment="Blackjack-v1", natural=False, sab=False)


def settings(smoke=False):
    return dict(smoke=smoke, seeds=list(SEEDS), fixed_games=100 if smoke else 10_000,
                training_games=200 if smoke else 50_000, evaluation_games=100 if smoke else 10_000,
                checkpoints=[10, 50, 100] if smoke else [100, 1000, 10_000])


def cached(path, config):
    if (path / "summary.json").exists():
        if read_json(path / "summary.json")["config"] != config:
            raise ValueError(f"Configuration conflict: {path}")
        return True
    if path.exists():
        raise ValueError(f"Incomplete existing run; preserve and inspect before retrying: {path}")
    return False


def execute(root, stage="all", smoke=False):
    config = settings(smoke)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else dict(
        settings=config, versions={"python":platform.python_version(), **{p:importlib.metadata.version(p)
                                  for p in ("gymnasium", "numpy", "matplotlib", "pytest")}},
        action_rng_rule="SHA256('phase|policy|seed') first 8 bytes, unsigned big endian; Python random.Random",
        stages=[], runs=[], results=dict(fixed="fixed-policy/", training="q-learning/", evaluation="evaluation/",
                                         tables="tables/", plots="plots/", verification="verification/"))
    if "protected_files" not in manifest:
        protected = [ROOT / "README.md", *sorted((ROOT / "data").glob("*.csv")),
                     *sorted((ROOT / "handwritten").rglob("*.jpg")), *sorted((ROOT / "paper").rglob("*.jpg")),
                     *sorted((ROOT / "outputs/paper-replay").glob("*"))]
        manifest["protected_files"] = {str(p.relative_to(ROOT)):digest(p) for p in protected if p.is_file()}
    manifest["parameters"] = dict(environment="Blackjack-v1", natural=False, sab=False,
                                  gamma=1.0, alpha=.1, initial_v_q=0, action_limit=100,
                                  model_tolerance=1e-6, model_max_sweeps=10_000,
                                  epsilon=[.2,0], rewards=["standard","draw_bonus"],
                                  draw_bonus=.5, block_size=1000)
    manifest["evaluation_seed_map"] = {str(s):s+1000 for s in SEEDS}
    if manifest["settings"] != config:
        raise ValueError("Smoke/full configuration conflict")
    stages = ("fixed", "train", "evaluate", "report", "verify") if stage == "all" else (stage,)
    for current in stages:
        if current == "fixed":
            for threshold in (20, 17):
                for seed in SEEDS:
                    policy = f"hit_below_{threshold}"
                    path = root / "fixed-policy" / policy / f"seed-{seed}"
                    run = run_config("required" if threshold == 20 else "additional", policy, seed, config["fixed_games"])
                    if not cached(path, run):
                        rows = play_run(path, run, lambda s: threshold_action(s, threshold))
                        fit_fixed(path, threshold, config["checkpoints"])
                        write_json(path / "summary.json", dict(config=run, metrics=episode_metrics(rows)))
                    print(f"Fixed completed: {policy}, seed {seed}", flush=True)
        elif current == "train":
            for scheme in ("standard", "draw_bonus"):
                for epsilon in (.2, 0.0):
                    for seed in SEEDS:
                        policy = f"q_{scheme}_eps{epsilon:g}"
                        run = run_config("required" if scheme == "standard" else "additional", policy, seed,
                                         config["training_games"], scheme, epsilon)
                        path = root / "q-learning" / policy / f"seed-{seed}"
                        if not cached(path, run):
                            train_q(path, run)
                        print(f"Training completed: {policy}, seed {seed}", flush=True)
        elif current == "evaluate":
            policies = ["hit_below_20", "hit_below_17"] + [f"q_{r}_eps{e:g}" for r in ("standard", "draw_bonus") for e in (.2, 0.0)]
            for policy in policies:
                for seed in SEEDS:
                    run = run_config("required" if policy == "hit_below_20" or policy.startswith("q_standard") else "additional",
                                     policy, seed + 1000, config["evaluation_games"])
                    run["training_seed"] = seed
                    path = root / "evaluation" / policy / f"seed-{seed+1000}"
                    if not cached(path, run):
                        learner = load_q(root / "q-learning" / policy / f"seed-{seed}") if policy.startswith("q_") else None
                        frozen_evaluate(path, run, learner, int(policy.rsplit("_", 1)[1]) if learner is None else None)
                    print(f"Evaluation completed: {policy}, seed {seed+1000}", flush=True)
        elif current == "report":
            from .part_d_reports import report
            report(root)
        elif current == "verify":
            from .part_d_verify import verify
            verify(root)
        if current not in manifest["stages"]:
            manifest["stages"].append(current)
        manifest["runs"] = [str(p.relative_to(root)) for folder in ("fixed-policy", "q-learning", "evaluation")
                            for p in sorted((root / folder).glob("*/*/summary.json"))]
        manifest["actual_totals"] = {folder:sum(read_json(p)["metrics"]["requested_games"]
                  for p in (root/folder).glob("*/*/summary.json"))
                  for folder in ("fixed-policy","q-learning","evaluation")}
        write_json(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "fixed", "train", "evaluate", "report", "verify"), nargs="?", default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / ("part-d-smoke" if args.smoke else "part-d")
    execute(output, args.stage, args.smoke)


if __name__ == "__main__":
    main()
