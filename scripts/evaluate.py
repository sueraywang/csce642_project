#!/usr/bin/env python3
import argparse
import json


def main():
    p = argparse.ArgumentParser(description="Evaluate deterministic policies on held-out seeds")
    p.add_argument("checkpoint")
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=["ovphysx", "isaac", "fixture"], default="ovphysx")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    from runtime import bootstrap
    bootstrap(args.backend)
    app = None
    if args.backend == "isaac":
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=not args.render, device=args.device).app
    try:
        from composite_motion.evaluation import evaluate
        result = evaluate(args.checkpoint, args.output, args.backend, args.device,
                          args.episodes, args.num_envs, args.seed, args.render)
        print(json.dumps(result["metrics"], indent=2))
    except BaseException:
        import traceback
        traceback.print_exc()
        import sys
        sys.stderr.flush()
        raise
    finally:
        if app:
            app.close()


if __name__ == "__main__":
    main()
