"""Run worldharness eval TASK --config FILE --gpu N --output DIR."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description="Run WorldHarness on the WorldLeague R1 robot.")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("eval")
    evaluate.add_argument("task")
    evaluate.add_argument("--config", type=Path, required=True)
    evaluate.add_argument("--gpu", type=int, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--benchmark", type=Path)
    evaluate.add_argument("--action-mode", choices=["parameterized", "fixed-repeat"], default="parameterized")
    evaluate.add_argument("--record-trajectory", action="store_true")
    evaluate.add_argument("--record", dest="recording_mode", action="store_const", const="snapshots",
                   help="Record an episode video using snapshots")
    evaluate.add_argument("--recording-mode", choices=("snapshots", "constant_fps", "demo"),
                   help="Export MP4 videos; demo records 1080p views at their original aspect ratio at 5 Hz")
    scene = commands.add_parser("scene")
    scene.add_argument("--source", type=Path, required=True)
    scene.add_argument("--instruction", required=True)
    scene.add_argument("--gpu", type=int, required=True)
    scene.add_argument("--port", type=int, default=8615)
    scene.add_argument("--seed", type=int, default=0)
    scene.add_argument("--record", dest="recording_mode", action="store_const", const="snapshots",
                   help="Record an episode video using snapshots")
    scene.add_argument("--recording-mode", choices=("snapshots", "constant_fps", "demo"),
                   help="Export MP4 videos; demo records 1080p views at their original aspect ratio at 5 Hz")
    scene.add_argument("--recording-dir", type=Path, default=Path("recordings"))
    client = commands.add_parser("run")
    client.add_argument("--url", required=True)
    client.add_argument("--public-task", type=Path, required=True)
    client.add_argument("--config", type=Path, required=True)
    client.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "scene":
        from .r1 import serve_scene
        return serve_scene(args.source, args.instruction, args.gpu, args.port, args.seed, args.recording_mode, args.recording_dir)
    import yaml
    if args.command == "eval":
        from worldleague.resources import evaluation_config
        args.config = evaluation_config(args.config)
    config = yaml.safe_load(args.config.read_text())
    if args.command == "run":
        import asyncio
        import json
        from .runner import run
        result, answer = asyncio.run(run(args.url, json.loads(args.public_task.read_text()), config, args.output))
        print(json.dumps({"termination": result["termination_reason"], "answer": answer}))
        return int(result["termination_reason"] in ("runtime_error", "model_error"))

    command = [sys.executable, "-m", "worldleague"]
    if args.benchmark is not None:
        command.extend(["--benchmark", str(args.benchmark)])
    command.extend([
        "eval", args.task,
        *(["--config", str(args.config.resolve())] if "policy" in config else ["--harness", "worldharness:play"]),
        "--gpu", str(args.gpu),
        "--output", str(args.output),
        "--seed", str(args.seed),
        "--action-mode", args.action_mode,
    ])
    if args.recording_mode:
        command.extend(["--recording-mode", args.recording_mode])
    if args.record_trajectory:
        command.append("--record-trajectory")
    env = dict(
        os.environ,
        WORLDHARNESS_CONFIG=str(args.config.resolve()),
        WORLDHARNESS_OUTPUT=str(args.output.resolve()),
    )
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()
