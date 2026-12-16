import argparse

from src import config


def _add_perturb_args(parser):
    """Add common perturbation CLI flags to a subparser."""
    parser.add_argument(
        "--perturb-xy", type=float, default=None,
        help="Cube XY perturbation range in meters (default: PERTURB_XY_RANGE from config).",
    )
    parser.add_argument(
        "--perturb-z", type=float, default=None,
        help="Cube Z perturbation range in meters (default: PERTURB_Z_RANGE from config).",
    )
    parser.add_argument(
        "--perturb-yaw", type=float, default=None,
        help="Cube yaw perturbation range in radians (default: PERTURB_YAW_RANGE from config).",
    )
    parser.add_argument(
        "--perturb-pitch", type=float, default=None,
        help="Cube pitch perturbation range in radians (default: PERTURB_PITCH_RANGE from config).",
    )
    parser.add_argument(
        "--perturb-roll", type=float, default=None,
        help="Cube roll perturbation range in radians (default: PERTURB_ROLL_RANGE from config).",
    )


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Planner-guided residual RL pipeline entry point. Pick a subcommand.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    sub.add_parser("pick-place", help="M1 classical pick-and-place demo (PyBullet GUI).")
    sub.add_parser("init-dev", help="Init/dev sandbox scene.")

    train_p = sub.add_parser("train", help="M2: train PPO residual policy (headless).")
    train_p.add_argument(
        "--mode", choices=["hybrid", "rl_only"], default="hybrid",
        help="Policy variant: hybrid (PD + bounded residual) or rl_only (pure RL, no PD).",
    )
    train_p.add_argument(
        "--total-timesteps", type=int, default=None,
        help="Override PPO_TOTAL_TIMESTEPS from config (e.g. 200000 for a diagnostic run).",
    )
    train_p.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel collector workers (default: PPO_NUM_COLLECTOR_WORKERS from config).",
    )
    train_p.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility (seeds PyTorch, NumPy, Python random).",
    )
    train_p.add_argument(
        "--resume", type=str, default=None, metavar="PATH",
        help="Resume training from a checkpoint .pt file (loads actor, critic, optimizer state).",
    )

    eval_p = sub.add_parser("eval", help="M2: evaluate planner-only / hybrid / rl-only.")
    eval_default = bool(getattr(config, "EVAL_VERBOSE_EPISODES", False))
    verbose_group = eval_p.add_mutually_exclusive_group()
    verbose_group.add_argument(
        "--verbose", dest="verbose", action="store_true", default=eval_default,
        help="Print per-episode diagnostic line (default from config: %(default)s).",
    )
    verbose_group.add_argument(
        "--quiet", dest="verbose", action="store_false",
        help="Suppress per-episode diagnostics.",
    )
    eval_p.add_argument(
        "--hybrid-model", default=None,
        help="Path to hybrid .pt (default: results/m2/models/final_model.pt).",
    )
    eval_p.add_argument(
        "--rl-only-model", default=None,
        help="Path to rl_only .pt (default: auto-discover results/m2/models_rl_only/final_model.pt).",
    )
    eval_p.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel eval workers (default: EVAL_NUM_WORKERS from config).",
    )

    demo_p = sub.add_parser(
        "residual-demo",
        help="M2: full pick-and-place using the trained residual policy.",
    )
    demo_p.add_argument(
        "--mode", choices=["hybrid", "planner_only", "rl_only"], default="hybrid",
        help="Control mode: hybrid (PD+residual), planner_only (PD only, residual zeroed), rl_only.",
    )
    demo_p.add_argument(
        "--no-retry", action="store_true", default=False,
        help="Disable grasp retry (single attempt, matches eval framework behavior).",
    )
    _add_perturb_args(demo_p)

    ms_p = sub.add_parser("multi-seed",
                          help="M3: multi-seed train + eval orchestrator.")
    ms_p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ms_p.add_argument("--modes", nargs="+", default=["hybrid", "rl_only"],
                      choices=["hybrid", "rl_only"])
    ms_p.add_argument("--root", default="results/m3")
    ms_p.add_argument("--total-timesteps", type=int, default=None)
    ms_p.add_argument("--workers", type=int, default=None)
    ms_p.add_argument("--force-retrain", action="store_true")
    ms_p.add_argument("--force-reeval", action="store_true")
    ms_p.add_argument("--train-only", action="store_true")
    ms_p.add_argument("--eval-only", action="store_true")

    agg_p = sub.add_parser("aggregate-seeds",
                           help="M3: aggregate per-seed eval JSONs into one summary.")
    agg_p.add_argument("--index", required=True,
                       help="Path to multi_seed_index.json.")
    agg_p.add_argument("--out", default=None,
                       help="Output path (default: <index dir>/eval_aggregate.json).")

    gg_p = sub.add_parser("train-grasp-gate",
                          help="M3: train learned grasp gate from logged dataset.")
    gg_p.add_argument("--dataset", default=None,
                      help="Path to grasp_dataset.jsonl (default: from config).")
    gg_p.add_argument("--out", default=None,
                      help="Where to write grasp_gate.pt (default: from config).")
    gg_p.add_argument("--epochs", type=int, default=80)
    gg_p.add_argument("--batch-size", type=int, default=64)
    gg_p.add_argument("--lr", type=float, default=1e-3)
    gg_p.add_argument("--seed", type=int, default=0)

    return parser


def main():
    args = _build_parser().parse_args()

    if args.command == "pick-place":
        from src.demo.pick_place import run_pick_place_demo
        run_pick_place_demo()
    elif args.command == "init-dev":
        from src.demo.init_dev import run_init_dev
        run_init_dev()
    elif args.command == "train":
        from src.rl.train import train
        train(mode=args.mode, total_timesteps=args.total_timesteps,
              num_workers=args.workers, seed=args.seed,
              resume_path=args.resume)
    elif args.command == "eval":
        from src.rl.evaluate import run_evaluation
        run_evaluation(
            model_path=args.hybrid_model,
            rl_only_model_path=args.rl_only_model,
            verbose_episodes=args.verbose,
            num_workers=args.workers,
        )
    elif args.command == "residual-demo":
        from src.demo.pick_place_residual import run_pick_place_with_residual
        run_pick_place_with_residual(
            mode=args.mode,
            perturb_xy_range=args.perturb_xy,
            perturb_z_range=args.perturb_z,
            perturb_yaw_range=args.perturb_yaw,
            perturb_pitch_range=args.perturb_pitch,
            perturb_roll_range=args.perturb_roll,
            allow_grasp_retry=not args.no_retry,
        )
    elif args.command == "multi-seed":
        if args.train_only and args.eval_only:
            raise SystemExit("--train-only and --eval-only are mutually exclusive")
        from src.rl.multi_seed import run_multi_seed
        run_multi_seed(
            seeds=args.seeds, modes=tuple(args.modes), root=args.root,
            total_timesteps=args.total_timesteps, num_workers=args.workers,
            force_retrain=args.force_retrain, force_reeval=args.force_reeval,
            train_only=args.train_only, eval_only=args.eval_only,
        )
    elif args.command == "aggregate-seeds":
        from src.evaluations.aggregate_seeds import aggregate_from_index
        aggregate_from_index(args.index, args.out)
    elif args.command == "train-grasp-gate":
        from src.rl.grasp_gate import train_classifier
        train_classifier(
            dataset_path=args.dataset, model_path=args.out,
            epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, seed=args.seed,
        )


if __name__ == "__main__":
    main()
