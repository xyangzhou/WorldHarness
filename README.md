<div align="center">

<h1>WorldHarness</h1>

<p><strong>A vision-language model interface for the R1 robot in WorldLeague</strong></p>

<p>
  <a href="https://github.com/xyangzhou/WorldLeague">WorldLeague benchmark</a> ·
  <a href="https://huggingface.co/datasets/xyangzhou/WorldLeague">Dataset</a> ·
  <a href="#run-a-benchmark-episode">Quick start</a>
</p>

</div>

WorldHarness lets a vision-language model (VLM) decide where to move, what to grasp and how to recover when a motion stops early. The model chooses one base, arm, trunk or gripper command at a time. The R1 controller executes it and returns camera views and measured feedback. WorldLeague supplies the task, sets the decision budget and scores the resulting trajectory.

<p align="center">
  <img src="assets/worldharness.png" width="460" alt="WorldHarness loop from the public goal and camera views to an R1 command, execution feedback and the next decision">
</p>

## How a turn works

The model starts with the public instruction, an overview of the scene and the robot’s camera views. On later turns it can use a wrist view to inspect a grasp, query depth at a pixel or across a region, or recall a previously delivered image with `read_historical_rgb`. It can save a short note with each decision.

In the default action mode, the model can specify how far to move or turn. The next turn includes the controller’s feedback and a fresh observation. In the paper’s tower task (T21), Sol reached an arm joint limit after placing the first box. It went on to place the second box and release both hands, leaving the tower upright. Physics continues during inference, so a released object can shift between observations. [Trajectory examples](https://github.com/xyangzhou/WorldLeague#trajectory-visualization)

## Run a benchmark episode

Use the R1 simulator environment with OmniGibson 3.7.1, Isaac Sim 4.5.0, an NVIDIA GPU and the licensed BEHAVIOR-1K assets. The commands below assume sibling WorldHarness and WorldLeague checkouts. Run them from the WorldHarness directory. [WorldLeague installation](https://github.com/xyangzhou/WorldLeague#installation)

```bash
python -m pip install -e '.[simulation]' -e '../WorldLeague[simulation]'
export OMNIGIBSON_DATA_PATH=/path/to/behavior
export WORLDLEAGUE_BENCHMARK="$PWD/../WorldLeague/benchmark"
```

If you already have the dataset, point `WORLDLEAGUE_BENCHMARK` to the directory containing `catalogue.json`. For a fresh checkout, download it once with `git clone https://huggingface.co/datasets/xyangzhou/WorldLeague "$WORLDLEAGUE_BENCHMARK"`.

WorldLeague ships the following presets. Set the indicated API key in your shell. [Preset YAML files](https://github.com/xyangzhou/WorldLeague/tree/main/configs/vlm)

| Preset | Model endpoint | API key variable |
| --- | --- | --- |
| `deepseek-low-smoke` | DeepSeek via Vercel AI Gateway, capped at two decisions with terminal QA disabled | `AI_GATEWAY_API_KEY` |
| `deepseek-low` | DeepSeek via Vercel AI Gateway | `AI_GATEWAY_API_KEY` |
| `luna-medium`, `sol-medium` | OpenAI Responses | `OPENAI_API_KEY` |

Start with T04, where R1 explores an entryway and a kitchen to determine whether they are directly connected. The short run exercises the model connection and leaves the simulator running. Its URL and process ID are in `runs/smoke/T04/result.json`. Use a fresh output directory for each run.

```bash
worldharness eval T04 --config deepseek-low-smoke --gpu 0 --seed 0 --output runs/smoke/T04
```

For a scored episode, choose a full preset. Both CLIs use the same WorldLeague evaluator. This example records the camera observations as well.

```bash
worldleague eval T04 --config luna-medium --gpu 0 --seed 0 --record-trajectory --output runs/luna/T04
worldleague profile runs/luna
```

Read `runs/luna/T04/steps.jsonl` for the sequence of decisions and `trajectory_frames.jsonl` for their recorded views. In `result.json`, `interactive_score` measures progress toward the physical goal (0–100), `physical_success` records whether all requirements held, and `terminal_qa` grades the final answers separately (0–100). A metric with no measurement is `null`. [Scoring rules](https://github.com/xyangzhou/WorldLeague/blob/main/docs/scoring.md)

## Run a supplied scene

For a task of your own, start an R1 endpoint with an ESI scene record. Keep this process running in the first terminal.

```bash
worldharness scene --source /path/to/esi-question.json --instruction "Inspect the room." --gpu 0 --port 8615
```

The scene command uses the installed WorldLeague ESI helpers when a local ESI checkout is absent. To use a specific ESI checkout, set `WORLDHARNESS_ESI_ROOT` to its root directory.

Save the public episode description as `public-task.json`. Its `instruction` must match the scene command. This example allows four decisions and omits terminal questions.

```json
{
  "episode_id": "room-inspection",
  "instruction": "Inspect the room.",
  "public_task": {
    "objective": "Inspect the room.",
    "success_criteria": "Turn the robot to observe both sides of the room.",
    "environment": "An indoor scene observed through the R1 cameras.",
    "constraints": []
  },
  "max_steps": 4,
  "action_mode": "parameterized"
}
```

In a second terminal with the same environment, pass the endpoint URL, the public task and a policy YAML file. The standalone runner writes the episode summary to `runs/inspection/summary.json` and returns any terminal answers to the caller.

```bash
worldharness run --url http://127.0.0.1:8615 --public-task public-task.json \
  --config ../WorldLeague/configs/vlm/deepseek-low.yaml --output runs/inspection
```

## Adapt the harness

| To change | Start here |
| --- | --- |
| What the model sees and remembers | [Prompt components](src/worldharness/prompts) and [prompt assembly](src/worldharness/agent/prompts.py) |
| The model or provider | Copy a WorldLeague preset, edit its `policy` settings and pass the YAML path to `--config`. The bundled presets use `policy.type: worldharness`. |
| How R1 executes a command | [Action compiler](src/worldharness/core/action_compiler.py), [R1 controller setup](src/worldharness/r1.py) and [robot defaults](src/worldharness/defaults) |
| The benchmark policy loop | [WorldLeague’s plugin guide](https://github.com/xyangzhou/WorldLeague/blob/main/docs/plugins.md) describes the public turn protocol. The lightweight `worldharness:play` plugin also supports existing flat Chat Completions configurations. |

## Acknowledgments and citation

WorldHarness adapts the R1 action and observation interfaces from [Show-Harness-Explore](https://github.com/XuanCheg/Show-Harness-Explore). The repository includes the [project license](LICENSE) and [upstream license](LICENSE-WorldHarness).

If you use WorldHarness, please cite *WorldLeague: Benchmarking Physical Agency*. [BibTeX](https://github.com/xyangzhou/WorldLeague#citations)
