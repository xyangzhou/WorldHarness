"""Separate, correlated JSONL traces of public model outputs and runner inputs."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .decision import final_text_only


INPUT_LOG = "model_inputs.jsonl"
OUTPUT_LOG = "model_outputs.jsonl"
WORLD_LOG = "world_observations.jsonl"
SCHEMA = "agent_trace_v1"
PRIVATE_FIELDS = frozenset(("reasoning_content", "reasoning_text", "analysis", "encrypted_content",
                            "chain_of_thought", "raw_reasoning"))
SECRET_FIELDS = frozenset(("control_token", "api_key", "authorization"))


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def compact_json(value):
    """Retain JSON structure while removing binary payloads, secrets and raw reasoning."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            lower = key.lower()
            if lower in PRIVATE_FIELDS or lower in ("sha256", "png_sha256"):
                continue
            if lower in SECRET_FIELDS:
                result[key] = "[redacted]"
            elif lower in ("png_base64", "npy_base64", "base64", "bytes"):
                result[key] = "[binary omitted]"
            elif key == "data" and value.get("type") in ("image", "audio"):
                result[key] = "rgb" if value["type"] == "image" else "audio"
            elif key == "text" and value.get("type") == "text" and isinstance(item, str):
                # MCP often mirrors structured_content as a JSON text block.
                # Keep that mirror structured, and sanitize nested encoded sensors.
                try:
                    result[key] = compact_json(json.loads(item))
                except ValueError:
                    result[key] = item
            else:
                result[key] = compact_json(item)
        return result
    if isinstance(value, (tuple, list)):
        return [compact_json(item) for item in value]
    if isinstance(value, str) and value.startswith("data:") and ";base64," in value:
        return "rgb" if value.startswith("data:image/") else "[binary omitted]"
    return value


def public_summary(value, *, source):
    """Only explicitly labelled public summaries, never generic reasoning text/content."""
    if isinstance(value, str):
        texts = [value]
    elif isinstance(value, list):
        texts = [part["text"] for part in value if isinstance(part, dict)
                 and part.get("type") == "summary_text" and isinstance(part.get("text"), str)]
    else:
        texts = []
    text = "\n".join(texts).strip()
    if not text:
        return None
    try:
        final_text_only(text)
    except RuntimeError:
        return None
    return {"status": "available", "source": source, "text": text}


def model_metadata(metadata):
    # Keep the same public metadata contract as steps.jsonl. Unknown custom
    # metadata cannot silently smuggle hidden analysis into either trace.
    allowed = ("usage", "image_inputs", "model", "reasoning_effort", "structured_output",
               "reasoning_summary", "public_messages", "depth_query_count", "timings", "native_session",
               "world_observation", "qa_response", "backend", "history_owner")
    return compact_json({key: metadata[key] for key in allowed if key in metadata})


def uses_structured_transport(agent):
    backend = agent.get("backend")
    return (backend == "codex" or (backend == "local_http" and agent.get("structured_output", True))
            or (backend in ("openai_chat_completions", "openai_responses")
                and agent.get("structured_output", False)))


def image_placeholders(projection):
    return [dict(item, type="depth" if item["name"].endswith("_depth_m") else "rgb",
                 data="depth" if item["name"].endswith("_depth_m") else "rgb") for item in projection]


class EpisodeTrace:
    def __init__(self, output, *, reconstructed=False):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.reconstructed = reconstructed
        self.stamp = {"step": 0, "attempt": None, "action_step": None, "snapshot_id": None}
        self.headers_written = False
        self._stream_messages = []
        if any((self.output / name).exists() for name in (INPUT_LOG, OUTPUT_LOG, WORLD_LOG)):
            raise ValueError("Use a new trace directory to preserve existing JSONL logs.")
        for name in (INPUT_LOG, OUTPUT_LOG, WORLD_LOG):
            (self.output / name).touch(exist_ok=False)

    @property
    def files(self):
        return {"inputs": str(self.output / INPUT_LOG), "outputs": str(self.output / OUTPUT_LOG),
                "world_observations": str(self.output / WORLD_LOG)}

    def set_stamp(self, step, attempt=None, observation=None, *, action_step=None, snapshot_id=None):
        if (step, attempt) != (self.stamp["step"], self.stamp["attempt"]):
            self._stream_messages = []
        self.stamp = {"step": step, "attempt": attempt,
                      "action_step": observation.action_step if observation is not None else action_step,
                      "snapshot_id": observation.snapshot_id if observation is not None else snapshot_id}

    def write(self, filename, event, *, at=None, **fields):
        row = {"schema": SCHEMA, "event": event, "timestamp": at or timestamp(),
               **self.stamp, "reconstructed": self.reconstructed, **compact_json(fields)}
        # Close each line immediately; a later timeout/cancel/robot failure cannot
        # leave the completed model response waiting for an execution boundary.
        with (self.output / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def headers(self, request, agent, *, at=None, global_prompt=None, task_text=None,
                global_status="recorded"):
        if self.headers_written:
            return
        structured = uses_structured_transport(agent)
        self.write(INPUT_LOG, "global_prompt", at=at, prompt=(request.global_prompt(structured=structured)
                   if request is not None else global_prompt), status=global_status,
                   developer_instructions=agent.get("developer_instructions"), agent=agent,
                   scope="application instructions; provider-internal prompts are not exposed")
        self.write(INPUT_LOG, "task_prompt", at=at,
                   prompt=request.observation.task_text if request is not None else task_text)
        self.headers_written = True

    def step_input(self, request, agent, projection, *, at=None):
        from .depth_inputs import depth_access

        structured = uses_structured_transport(agent)
        self.write(INPUT_LOG, "step_input", at=at,
                   prompt=request.structured_prompt() if structured else request.prompt(),
                   response_schema=request.structured_schema if structured else None,
                   validation_schema=request.schema,
                   observation=request.observation.metadata(), images=image_placeholders(projection),
                   model_sensor_snapshot_id=request.sensor_inputs.snapshot_id,
                   model_sensor_captured_at=request.sensor_inputs.captured_at,
                   prompt_phase=request.prompt_phase, decision_step=request.decision_step,
                   raw_depth=depth_access(request.sensor_inputs),
                   retry_feedback=request.feedback,
                   transport="structured" if structured else "canonical",
                   passed_to_model=True)

    def response(self, raw, metadata, *, at=None):
        raw = final_text_only(raw)
        metadata = model_metadata(metadata)
        wire = metadata.get("structured_output", {}).get("raw_output", raw)
        final_text_only(wire)
        summary = metadata.get("reasoning_summary") or {
            "status": "unavailable", "source": None, "text": None,
            "reason": "not_recorded" if self.reconstructed else "no_explicit_public_summary_returned"}
        self.write(OUTPUT_LOG, "model_output", at=at, public_output=wire,
                   normalized_output=raw, reasoning_summary=summary,
                   public_messages=metadata.get("public_messages"),
                   public_messages_status=("recorded" if "public_messages" in metadata else
                                           "not_recorded" if self.reconstructed else "not_exposed"),
                   usage=metadata.get("usage", {}), status="received",
                   **{key: metadata[key] for key in ("backend", "history_owner") if key in metadata})
        observation = metadata.get("world_observation")
        if isinstance(observation, str):
            self.write(WORLD_LOG, "world_observation", at=at, text=final_text_only(observation),
                       source="model_public_output", injected_into_runner_prompts=False,
                       used_by_controller=False, used_by_scorer=False,
                       native_history="model-authored public output remains in the native conversation")

    def request_error(self, error, *, status="model_error", at=None):
        self.write(OUTPUT_LOG, "model_output", at=at, status=status, error=str(error),
                   public_output=None, normalized_output=None,
                   public_messages=list(self._stream_messages) if self._stream_messages else None,
                   public_messages_status="partial" if self._stream_messages else "no_response",
                   reasoning_summary={"status": "unavailable", "source": None, "text": None,
                                      "reason": "no_response"})

    def public_event(self, event):
        event = dict(event)
        kind = event.pop("event")
        if kind == "public_message":
            text = final_text_only(event["text"])
            self._stream_messages.append(text)
        elif kind != "public_reasoning_summary":
            raise ValueError("Unsupported public output event.")
        self.write(OUTPUT_LOG, kind, **event)

    def validation(self, error, *, at=None):
        self.write(OUTPUT_LOG, "validation", at=at, accepted=error is None, error=error)

    def mcp_response(self, event):
        # The MCP structured return stays a JSON object. Image blocks contain
        # only a marker, and mirrored text is parsed into JSON before writing.
        self.write(INPUT_LOG, "mcp_response", **event, passed_to_model=False,
                   source="runner_mcp", stamp_phase="current_decision_boundary")

    def depth_response(self, event):
        self.write(INPUT_LOG, "mcp_response", **event, stamp_phase="current_decision_boundary")

    def observation(self, observation, *, phase):
        self.write(INPUT_LOG, "observation", observation=observation.metadata(), phase=phase,
                   source="canonical_environment", passed_to_model=False)

    def execution(self, result, *, at=None):
        self.write(INPUT_LOG, "execution_result", at=at, result=result,
                   source="canonical_environment", passed_to_model=False)

    def finish(self, summary):
        self.write(OUTPUT_LOG, "episode_end", at=summary["finished_at"],
                   termination_reason=summary["termination_reason"],
                   agent_decisions=summary["agent_decisions"], model_calls=summary["model_calls"],
                   decision_calls=summary.get("decision_calls"), request_accounting=summary.get("request_accounting"))
