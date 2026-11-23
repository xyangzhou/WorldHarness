"""Codex and locally served VLMs share exactly the same decision interface."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from PIL import Image

from .decision import DecisionInput, ModelError, ModelReply, final_text_only
from .image_inputs import image_inputs, RGB_TOOL, rgb_function, rgb_mcp_result, rgb_followup
from .depth_inputs import DEPTH_SERVER, DEPTH_TOOLS, DepthSnapshot, depth_access, depth_functions
from worldharness.core.action_compiler import unique_json_object
from .trace_log import public_summary, timestamp


CODEX_DECISION_INSTRUCTIONS = ("Decide one robot action from supplied inputs only. "
    "The wrist RGB image centre is not the gripper grasp centre: infer alignment from RGB, metric depth and camera geometry. "
    "When native depth is available, you may query ONLY depth_snapshot.read_depth_pixels and "
    "depth_snapshot.read_depth_region for exact numeric depth from the current supplied snapshot. "
    "Do not use tools other than these read-only depth queries, read files, or request robot motion through tools. "
    "Output only the required action JSON after any depth queries.")


def structured_reply(request, raw, metadata, *, structured=True):
    """Provider envelope is transport-only; preserve its exact final text in logs."""
    raw = final_text_only(raw)
    if structured and request.world_observation_log:
        metadata = dict(metadata, structured_output={"envelope": "command_world_observation", "raw_output": raw,
            "prompt": request.structured_prompt(), "schema": request.structured_schema})
        try:
            payload = json.loads(raw, object_pairs_hook=unique_json_object)
            required = {"command", "world_observation"} | ({"answer", "confidence", "reasoning"} if request.qa_response else set())
            if (isinstance(payload, dict) and set(payload) == required
                    and isinstance(payload["command"], dict)
                    and isinstance(payload["world_observation"], str)
                    and 1 <= len(payload["world_observation"]) <= 2048):
                observation = final_text_only(payload["world_observation"])
                metadata["world_observation"] = observation
                if request.qa_response:
                    metadata["qa_response"] = {key: payload[key] for key in ("answer", "confidence", "reasoning")}
                raw = json.dumps(payload["command"], allow_nan=False)
        except (ValueError, TypeError):
            pass
    elif structured and request.action_mode == "parameterized" and request.memory_mode == "none":
        metadata = dict(metadata, structured_output={"envelope": "command", "raw_output": raw,
            "prompt": request.structured_prompt(), "schema": request.structured_schema})
        try:
            payload = json.loads(raw, object_pairs_hook=unique_json_object)
            if isinstance(payload, dict) and set(payload) == {"command"} and isinstance(payload["command"], dict):
                raw = json.dumps(payload["command"], allow_nan=False)
        except (ValueError, TypeError):
            # Preserve invalid output for the runner's ordinary bounded retry.
            pass
    return ModelReply(raw, metadata)


class CodexAgent:
    def __init__(self, *, model="gpt-6-luna", reasoning_effort="medium", executable="codex", timeout_s=120,
                 reasoning_summary="concise", snapshot_cache=True):
        if reasoning_effort not in ("none", "low", "medium", "high", "xhigh", "max"):
            raise ValueError("Invalid Codex reasoning effort.")
        if not model or timeout_s <= 0:
            raise ValueError("A model and positive timeout are required.")
        if reasoning_summary not in ("none", "concise"):
            raise ValueError("Reasoning summary must be none or concise.")
        self.model, self.reasoning_effort = model, reasoning_effort
        self.executable, self.timeout_s = executable, timeout_s
        self.reasoning_summary = reasoning_summary
        self.snapshot_cache = snapshot_cache
        self._output_logger = None
        self._input_logger = None

    def attach_output_logger(self, logger):
        self._output_logger = logger

    def attach_input_logger(self, logger):
        self._input_logger = logger

    def _publish(self, event, **fields):
        if self._output_logger is not None:
            self._output_logger({"event": event, "at": timestamp(), **fields})

    def description(self):
        return {"backend": "codex", "model": self.model, "reasoning_effort": self.reasoning_effort,
                "timeout_s": self.timeout_s, "tools_enabled": list(DEPTH_TOOLS),
                "tool_scope": "read_only_current_supplied_native_depth_snapshot",
                "reasoning_summary": self.reasoning_summary,
                "developer_instructions": CODEX_DECISION_INSTRUCTIONS,
                "projection": "native_robot_rgb_metric_depth_robot_state_feedback_history"}

    async def decide(self, request: DecisionInput) -> ModelReply:
        # Neutral directory: no repository instructions, controller/debug files,
        # global MCP/apps/plugins or shell/browser/image-reading tools for the model.
        # The only optional tools read this supplied snapshot's native depth.
        timings = {}
        preparation_started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="worldharness-codex-") as directory:
            root = Path(directory)
            request.sensor_inputs.set_serialization_cache(self.snapshot_cache)
            image_started = time.perf_counter()
            request.sensor_inputs.save(root / "observation")
            timings["observation_serialization_time"] = time.perf_counter()-image_started
            schema, final = root / "action-schema.json", root / "final.json"
            schema.write_text(json.dumps(request.structured_schema), encoding="utf-8")
            cmd = [self.executable, "--no-daemon", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                   "--skip-git-repo-check", "--sandbox", "read-only", "--json", "--color", "never",
                   "--model", self.model, "--output-schema", str(schema), "--output-last-message", str(final)]
            config = {"model_reasoning_effort": self.reasoning_effort, "model_reasoning_summary": self.reasoning_summary,
                      "approval_policy": "never", "web_search": "disabled", "mcp_servers": {},
                      "project_doc_max_bytes": 0, "tools.view_image": False,
                      "developer_instructions": CODEX_DECISION_INSTRUCTIONS}
            has_depth = depth_access(request.sensor_inputs)["available"]
            # MCP needs its tool host even when general code-mode tools are off.
            config.update({"features.code_mode_host": has_depth, "features.code_mode": False,
                           "features.code_mode_only": False})
            if has_depth:
                prefix = "mcp_servers." + DEPTH_SERVER + "."
                config.update({prefix + "command": sys.executable,
                    prefix + "args": [str(Path(__file__).with_name("depth_mcp.py").resolve()), str(root / "observation")],
                    prefix + "enabled_tools": list(DEPTH_TOOLS), prefix + "required": True,
                    prefix + "startup_timeout_sec": 20, prefix + "tool_timeout_sec": 15,
                    prefix + "default_tools_approval_mode": "approve"})
                for tool in DEPTH_TOOLS:
                    config[prefix + "tools." + tool + ".output_token_limit"] = 50000
            for key, value in config.items():
                # JSON scalar syntax is TOML compatible; an empty map is a TOML inline table.
                cmd += ["-c", key + "=" + json.dumps(value)]
            for feature in ("shell_tool", "unified_exec", "apps", "plugins", "hooks",
                            "multi_agent", "browser_use", "browser_use_external", "computer_use",
                            "view_image", "image_generation", "skill_search", "memories", "sleep_tool", "goals"):
                cmd += ["--disable", feature]
            image_names = []
            image_started = time.perf_counter()
            for name, pixels, label, transform in image_inputs(request.sensor_inputs):
                image_names.append(name)
                path = root / "observation" / (name + "_model.png")
                if self.snapshot_cache:
                    path.write_bytes(request.sensor_inputs.artifacts().model_png(name, pixels, transform))
                else:
                    Image.fromarray(pixels).save(path, format="PNG")
                cmd += ["--image", str(path)]
            cmd.append("-")
            timings["model_image_preparation_time"] = time.perf_counter()-image_started
            timings["temporary_workspace_preparation_time"] = time.perf_counter()-preparation_started
            timings["model_input_preparation_time"] = timings["temporary_workspace_preparation_time"]
            process_started = time.perf_counter()
            try:
                process = await asyncio.create_subprocess_exec(
                    *cmd, cwd=root, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL, start_new_session=True, limit=1024 * 1024)
            except OSError as error:
                raise ModelError("Codex executable could not be started.") from error
            timings["model_process_startup_time"] = time.perf_counter()-process_started
            usage, messages, failures, summaries = {}, [], [], []
            depth_query_count = 0
            tool_started = {}
            timings["depth_tool_wall_time"] = 0.

            def consume_event(line):
                nonlocal usage, depth_query_count
                try:
                    event = json.loads(line)
                except ValueError:
                    return
                if not isinstance(event, dict):
                    return
                if event.get("type") == "thread.started":
                    timings.setdefault("model_application_startup_time", time.perf_counter()-process_started)
                item = event.get("item", {})
                if not isinstance(item, dict):
                    return
                kind = item.get("type", "")
                if kind == "mcp_tool_call":
                    if not has_depth or item.get("server") != DEPTH_SERVER or item.get("tool") not in DEPTH_TOOLS:
                        raise ModelError("Codex attempted an unauthorized tool operation; decision discarded.")
                    if event.get("type") == "item.started":
                        tool_started[item.get("id")] = time.perf_counter()
                    if event.get("type") == "item.completed":
                        begun = tool_started.pop(item.get("id"), None)
                        if begun is not None:
                            timings["depth_tool_wall_time"] += time.perf_counter()-begun
                        depth_query_count += 1
                        if self._input_logger is not None:
                            self._input_logger({"at": timestamp(), "tool": item["tool"], "server": DEPTH_SERVER,
                                "arguments": item.get("arguments"), "result": item.get("result"),
                                "error": item.get("error"), "item_id": item.get("id"),
                                "status": item.get("status"),
                                "source": "model_depth_mcp", "passed_to_model": True})
                elif kind in ("command_execution", "web_search", "file_change", "tool_call"):
                    raise ModelError("Codex attempted a tool operation; decision discarded.")
                if kind == "agent_message" and event.get("type") == "item.completed":
                    text = final_text_only(item.get("text", ""))
                    messages.append(text)
                    self._publish("public_message", text=text, item_id=item.get("id"),
                                  phase=item.get("phase"), source="codex.item.completed")
                elif kind == "reasoning" and event.get("type") == "item.completed":
                    summary = public_summary(item.get("summary"), source="codex.item.summary")
                    if summary is not None and self.reasoning_summary != "none":
                        summaries.append(summary["text"])
                        self._publish("public_reasoning_summary", summary=summary, item_id=item.get("id"))
                elif event.get("type") == "turn.completed":
                    usage = event.get("usage", {})
                elif event.get("type") in ("error", "turn.failed"):
                    detail = event.get("error", {})
                    failures.append(event.get("message") or (detail.get("message") if isinstance(detail, dict) else None)
                                    or "Codex turn failed.")
                # Generic reasoning.text, raw content and encrypted reasoning
                # cannot be distinguished as public summaries and are discarded.

            async def send_prompt():
                try:
                    process.stdin.write(request.structured_prompt().encode())
                    await process.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # Let the exit code and error events describe the failed turn.
                finally:
                    process.stdin.close()

            async def consume_stream():
                writer = asyncio.create_task(send_prompt())
                try:
                    # Consume public events while Codex is still running. Do not
                    # wait for its last-message file before logging commentary.
                    async for line in process.stdout:
                        consume_event(line.decode("utf-8", errors="replace"))
                    await writer
                    await process.wait()
                finally:
                    if not writer.done():
                        writer.cancel()
                    await asyncio.gather(writer, return_exceptions=True)

            try:
                await asyncio.wait_for(consume_stream(), self.timeout_s)
            except BaseException as error:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
                if isinstance(error, asyncio.TimeoutError):
                    raise ModelError("Codex model request timed out.") from None
                raise
            if process.returncode:
                raise ModelError(str(failures[-1]) if failures else "Codex exited without a model decision.")
            raw = final.read_text(encoding="utf-8") if final.is_file() else (messages[-1] if messages else "")
            timings["model_and_tool_wall_time"] = time.perf_counter()-process_started
            depth_timing = root / "depth_timing.json"
            if depth_timing.exists():
                timings.update(json.loads(depth_timing.read_text()))
            return structured_reply(request, raw, {"usage": usage, "image_inputs": image_names,
                "model": self.model, "reasoning_effort": self.reasoning_effort,
                "depth_query_count": depth_query_count,
                "timings": timings,
                "public_messages": messages,
                "reasoning_summary": public_summary("\n".join(summaries), source="codex.item.summary")})


class LocalHTTPAgent:
    """Future vLLM/SGLang/other local vision endpoint; no model deployment here."""

    def __init__(self, *, base_url, model, api_key="", timeout_s=120, structured_output=True, snapshot_cache=True):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or not model or timeout_s <= 0):
            raise ValueError("Use an HTTP(S) model URL without credentials/query and a model name.")
        self.base_url, self.model = base_url.rstrip("/"), model
        self.api_key, self.timeout_s, self.structured_output = api_key, timeout_s, structured_output
        self._input_logger = None
        self.snapshot_cache = snapshot_cache

    def attach_input_logger(self, logger):
        self._input_logger = logger

    def description(self):
        return {"backend": "local_http", "base_url": self.base_url, "model": self.model,
                "structured_output": self.structured_output, "timeout_s": self.timeout_s,
                "tools_enabled": list(DEPTH_TOOLS), "tool_scope": "read_only_current_supplied_native_depth_snapshot",
                "projection": "native_robot_rgb_metric_depth_robot_state_feedback_history"}

    def request_images(self, request):
        return image_inputs(request.sensor_inputs)

    def request_messages(self, request, content):
        return [{"role": "user", "content": content}]

    def generation_options(self, request):
        options = {"max_tokens": 1024 if request.memory_mode == "model_notes" else 128, "temperature": 0}
        if self.structured_output:
            options["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "robot_action", "strict": True, "schema": request.structured_schema}}
        return options

    def completed_messages(self, request, messages, raw):
        pass

    async def decide(self, request: DecisionInput) -> ModelReply:
        started = time.perf_counter()
        content = [{"type": "text", "text": request.structured_prompt() if self.structured_output else request.prompt()}]
        for name, rgb, label, transform in self.request_images(request):
            if self.snapshot_cache:
                png = request.sensor_inputs.artifacts().model_png(name, rgb, transform)
            else:
                buffer = io.BytesIO()
                Image.fromarray(rgb).save(buffer, format="PNG")
                png = buffer.getvalue()
            data = base64.b64encode(png).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
        payload = {"model": self.model, "messages": self.request_messages(request, content),
                   **self.generation_options(request)}
        snapshot = DepthSnapshot.from_observation(request.sensor_inputs)
        payload["tools"] = (depth_functions() if snapshot.arrays else []) + [rgb_function()]
        headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
        usage, depth_query_count = {}, 0
        self._retry_deadline_extension = 0.
        deadline = time.monotonic() + self.timeout_s
        preparation_time = time.perf_counter()-started
        model_started = time.perf_counter()
        try:
            while True:
                if hasattr(self, '_post'):
                    data = await self._post('/chat/completions', payload, deadline)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ModelError("Local model request timed out.")
                    response = await asyncio.to_thread(requests.post, self.base_url + "/chat/completions",
                                                       json=payload, headers=headers, timeout=remaining)
                    response.raise_for_status()
                    data = response.json()
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    value = data.get("usage", {}).get(key)
                    if isinstance(value, int):
                        usage[key] = usage.get(key, 0) + value
                message = data["choices"][0]["message"]
                calls = message.get("tool_calls") or []
                if not calls:
                    raw = message["content"]
                    if not isinstance(raw, str):
                        raise ValueError("Expected final text content.")
                    break
                # Provider analysis/reasoning fields never enter this projection.
                content = message.get("content")
                if content is not None:
                    content = final_text_only(content)
                payload["messages"].append({"role": "assistant", "content": content,
                                            "tool_calls": calls})
                rgb_messages = []
                for call in calls:
                    name = call["function"]["name"]
                    if call.get("type") != "function" or (name != RGB_TOOL and (not snapshot.arrays or name not in DEPTH_TOOLS)):
                        if hasattr(self, "record_tool_call"):
                            self.record_tool_call(name, status="rejected")
                        raise ModelError("Local model attempted an unauthorized tool operation.")
                    arguments = json.loads(call["function"]["arguments"], object_pairs_hook=unique_json_object)
                    if name == RGB_TOOL:
                        result, url = await rgb_mcp_result(request.sensor_inputs, arguments,
                            logger=self._input_logger, call_id=call['id'])
                        if hasattr(self, 'record_tool_call'):
                            self.record_tool_call(name)
                            if result.get('ok') is False:
                                self.record_tool_call(name, status='failed')
                        payload['messages'].append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result)})
                        if url is not None:
                            rgb_messages.append(rgb_followup(result, url))
                        continue
                    try:
                        result = (snapshot.pixels(**arguments) if name == "read_depth_pixels"
                                  else snapshot.region(**arguments))
                    except (ValueError, TypeError) as error:
                        result = {"ok": False, "snapshot_id": snapshot.snapshot_id, "error": str(error)}
                    if hasattr(self, "record_tool_call"):
                        self.record_tool_call(name)
                        if result.get("ok") is False:
                            self.record_tool_call(name, status="failed")
                    depth_query_count += 1
                    if self._input_logger is not None:
                        self._input_logger({"at": timestamp(), "tool": name, "arguments": arguments,
                            "result": result, "item_id": call["id"], "source": "model_depth_function",
                            "passed_to_model": True})
                    payload["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                                "content": json.dumps(result, allow_nan=False)})
                payload['messages'].extend(rgb_messages)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
            # HTTP error bodies may carry server debug/analysis; do not copy them.
            raise ModelError("Local model request failed or returned no final text.") from error
        summary = public_summary(data["choices"][0]["message"].get("reasoning_summary"),
                                 source="chat_completions.message.reasoning_summary")
        self.completed_messages(request, payload["messages"], raw)
        return structured_reply(request, raw, {"usage": usage, "model": self.model,
            "depth_query_count": depth_query_count,
            "timings": {"model_input_preparation_time": preparation_time,
                        "model_and_tool_wall_time": time.perf_counter()-model_started},
            "reasoning_summary": summary}, structured=self.structured_output)
