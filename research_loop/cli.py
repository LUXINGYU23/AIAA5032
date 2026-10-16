import argparse
import json
from pathlib import Path

from .agents import load_env
from .runner import METHODS, evaluate_holdout, run


def main():
    parser = argparse.ArgumentParser(description="Isolated research agents with budgeted Bayesian optimization")
    sub = parser.add_subparsers(dest="command", required=True)
    campaign = sub.add_parser("run")
    campaign.add_argument("--config", type=Path, required=True)
    campaign.add_argument("--output", type=Path, required=True)
    campaign.add_argument("--resume", action="store_true")
    campaign.add_argument("--stop-after", type=int)
    campaign.add_argument("--disable-token-limit", action="store_true",
                          help="Disable the campaign's cumulative token threshold; keep counting usage")
    campaign.add_argument("--evaluation-workers", type=int,
                          help="Concurrent isolated coloring evaluations; persisted across resume")
    campaign.add_argument("--method", choices=METHODS)
    campaign.add_argument("--seed", type=int)
    campaign.add_argument("--budget", type=int)
    campaign.add_argument("--env-file", type=Path, default=Path(".env"))
    holdout = sub.add_parser("holdout")
    holdout.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "holdout":
        print(json.dumps(evaluate_holdout(args.output), indent=2))
        return
    load_env(args.env_file)
    config = json.loads(args.config.read_text())
    for key in ("method", "seed", "budget"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    state = run(config, args.output, resume=args.resume, stop_after=args.stop_after,
                disable_token_limit=args.disable_token_limit, evaluation_workers=args.evaluation_workers)
    print(json.dumps({"status": state["status"], "output": str(args.output.resolve())}))
    if state["status"] not in {"completed", "paused"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
