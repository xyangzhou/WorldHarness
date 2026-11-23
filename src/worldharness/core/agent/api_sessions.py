"""Explicit HTTP API sessions. Run: python -m pytest tests/test_api_sessions.py.

The harness retains every multimodal input and replayable output in memory. Files
contain provenance only; opaque reasoning items and credentials are never logged.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import base64
from copy import deepcopy
from dataclasses import replace
import io
import json
import time

from PIL import Image
import numpy as np
import requests

from worldharness.core.action_compiler import unique_json_object
from .backends import structured_reply
from .decision import ModelError, final_text_only
from .depth_inputs import DEPTH_TOOLS, DepthSnapshot, depth_functions
from .local_http_session import LocalHTTPEpisodeSession
from .trace_log import timestamp
from .image_inputs import RGB_TOOL, rgb_function, rgb_mcp_result, rgb_followup, is_rgb_followup


class _APIEpisodeSession(LocalHTTPEpisodeSession):
    """Canonical prompts and snapshot tools shared by the two explicit dialects."""

    backend = ""

    def __init__(self, *, max_output_tokens=1024, temperature=None, reasoning_effort=None, **kwargs):
        super().__init__(**kwargs)
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer.")
        self.max_output_tokens = max_output_tokens
        self.temperature, self.reasoning_effort = temperature, reasoning_effort
        self._output_logger = None
        self.usage = {}
        self.transport_usage = {}
        self.usage_requests = 0
        self.usage_reported_requests = 0
        self.api_successes = self.api_failures = self.api_timeouts = self.api_retries = 0
        self.tool_counts = {key: Counter() for key in ('requested', 'executed', 'failed', 'rejected')}
        self._retry_deadline_extension = 0.
        self.tokenization_calls = 0

    def attach_output_logger(self, logger):
        self._output_logger = logger

    def prepare_request(self, request):
        if self.closed:
            raise ModelError("An ended API episode cannot be resumed.")
        return self.assembler.build(request, self.public_task, self.episode_configuration,
                                    first_turn=self.turn_count == 0)

    def _content(self, request, *, responses=False):
        if self.closed or request.assembled_prompt is None:
            raise ModelError("An open API episode and caller-supplied public prompt are required.")
        self.started_at = self.started_at or timestamp()
        content = [{"type": "input_text" if responses else "text", "text": request.structured_prompt()}]
        for name, rgb, label, transform in self.request_images(request):
            if self.snapshot_cache:
                png = request.sensor_inputs.artifacts().model_png(name, rgb, transform)
            else:
                buffer = io.BytesIO()
                Image.fromarray(rgb).save(buffer, format="PNG")
                png = buffer.getvalue()
            url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            content.append({"type": "input_image", "image_url": url} if responses else
                           {"type": "image_url", "image_url": {"url": url}})
        if self._input_logger is not None:
            self._input_logger({"at": timestamp(), "source": self.backend + "_conversation_projection",
                "sensor_snapshot_id": request.sensor_inputs.snapshot_id,
                "canonical_observation_id": request.observation.snapshot_id,
                "current_image_names": [name for name, *_ in self.request_images(request)],
                "history_turns": self.turn_count, "history_policy": getattr(self, "history_policy", "full_no_truncation"),
                "history_owner": "harness", "status": "prepared"})
        return content

    async def _post(self, endpoint, payload, deadline):
        from .api_accounting import write_attempt, tool_call, http500_retry_delay
        failures = timeouts = attempt = server_failures = 0
        while True:
            wait_for_operator = getattr(self, 'wait_for_operator', None)
            if callable(wait_for_operator):
                self._retry_deadline_extension += await wait_for_operator()
            remaining = deadline + self._retry_deadline_extension - time.monotonic()
            if remaining <= 0:
                raise ModelError("API model request timed out before dispatch.")
            headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
            attempt += 1
            self.usage_requests += 1
            started = time.monotonic()
            data, response = None, None
            try:
                response = await asyncio.wait_for(asyncio.to_thread(requests.post,
                    self.base_url + endpoint, json=deepcopy(payload), headers=headers, timeout=remaining), remaining)
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict) or data.get("error"):
                    raise ValueError("Invalid API response")
            except asyncio.CancelledError:
                self.api_failures += 1
                write_attempt(self, endpoint=endpoint, attempt=attempt, status='cancelled',
                    seconds=time.monotonic()-started)
                raise
            except (requests.RequestException, ValueError, asyncio.TimeoutError) as cause:
                timed_out = isinstance(cause, (requests.Timeout, asyncio.TimeoutError))
                code = getattr(getattr(cause, 'response', None), 'status_code', None)
                timed_out = timed_out or code in (408, 504)
                self.api_failures += 1
                self.api_timeouts += int(timed_out)
                timeouts += int(timed_out)
                failures += int(not timed_out)
                write_attempt(self, endpoint=endpoint, attempt=attempt,
                    status='timeout' if timed_out else 'error', seconds=time.monotonic()-started,
                    http_status=code, usage=data.get('usage') if isinstance(data, dict) else None)
                if code == 500:
                    failures -= 1
                    server_failures += 1
                    self.api_retries += 1
                    await asyncio.sleep(http500_retry_delay(server_failures))
                    self._retry_deadline_extension += time.monotonic() - started
                    continue
                server_failures = 0
                pause_on_rate_limit = getattr(self, 'pause_on_rate_limit', None)
                if code == 429 and callable(pause_on_rate_limit) and await pause_on_rate_limit(
                        getattr(cause, 'response', None), boundary='http_429_operation'):
                    failures -= 1
                    self.api_retries += 1
                    self._retry_deadline_extension += time.monotonic() - started
                    continue
                if failures >= 3 or timeouts >= 10:
                    body = getattr(getattr(cause, 'response', None), 'text', '').lower()
                    kind = 'context_length_exceeded' if any(x in body for x in
                        ('maximum context length', 'maximum model length', 'context length', 'max_tokens')) else 'http_error'
                    error = ModelError('API model request retry limit reached (' +
                        ('timeout' if timed_out else f'HTTP {code}, {kind}') + ').')
                    error.api_failure_kind = 'timeout' if timed_out else 'error'
                    error.api_attempts = attempt
                    raise error from cause
                self.api_retries += 1
                # A retry receives the same remaining model budget; world timing is untouched.
                self._retry_deadline_extension += time.monotonic() - started
                continue
            reported = data.get('usage')
            if isinstance(reported, dict) and any(type(reported.get(key)) is int for key in
                    ('prompt_tokens', 'input_tokens', 'completion_tokens', 'output_tokens', 'total_tokens')):
                self.usage_reported_requests += 1
                self._add_usage(self.transport_usage, reported)
            self.api_successes += 1
            write_attempt(self, endpoint=endpoint, attempt=attempt, status='success',
                seconds=time.monotonic()-started, usage=reported, http_status=getattr(response, 'status_code', None))
            calls = ((data.get('choices') or [{}])[0].get('message', {}).get('tool_calls') or [])
            names = [c.get('function', {}).get('name', 'invalid_name') for c in calls]
            names += [item.get('name', 'invalid_name') for item in data.get('output', [])
                      if isinstance(item, dict) and item.get('type') == 'function_call']
            for name in names:
                tool_call(self, name, status='requested')
            return data

    def record_tool_call(self, name, *, status='executed'):
        from .api_accounting import tool_call
        tool_call(self, name, status=status)

    def _tool_result(self, snapshot, *, name, arguments, call_id):
        if not snapshot.arrays or name not in DEPTH_TOOLS or not isinstance(call_id, str) or not call_id:
            import re
            public_name = name if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", name) else "invalid_name"
            self.record_tool_call(public_name, status="rejected")
            raise ModelError(f"API model attempted an unauthorized tool operation ({public_name}).")
        try:
            arguments = json.loads(arguments, object_pairs_hook=unique_json_object)
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be an object.")
        except (ValueError, TypeError) as error:
            self.record_tool_call(name, status="rejected")
            raise ModelError("API model returned invalid tool arguments.") from error
        try:
            result = (snapshot.pixels(**arguments) if name == "read_depth_pixels" else snapshot.region(**arguments))
        except (ValueError, TypeError) as error:
            result = {"ok": False, "snapshot_id": snapshot.snapshot_id, "error": str(error)}
        self.record_tool_call(name)
        if result.get("ok") is False:
            self.record_tool_call(name, status="failed")
        if self._input_logger is not None:
            self._input_logger({"at": timestamp(), "tool": name, "arguments": arguments,
                "result": result, "item_id": call_id, "source": "model_depth_function",
                "passed_to_model": True})
        return json.dumps(result, allow_nan=False)

    @staticmethod
    def _add_usage(target, usage):
        for key, value in usage.items():
            if type(value) is int:
                target[key] = target.get(key, 0) + value
            elif isinstance(value, dict):
                nested = target.setdefault(key, {})
                _APIEpisodeSession._add_usage(nested, value)

    def _complete(self, request, history, raw, usage, depth_count, started, preparation):
        raw = final_text_only(raw)
        if not raw.strip():
            raise ModelError("API model returned no final text.")
        self.history = history
        self.turn_count += 1
        self.sensor_ids.append(request.sensor_inputs.snapshot_id)
        self.canonical_ids.append(request.observation.snapshot_id)
        self._add_usage(self.usage, usage)
        self._save()
        return structured_reply(request, raw, {"backend": self.backend, "history_owner": "harness",
            "usage": usage, "model": self.model, "depth_query_count": depth_count,
            "timings": {"model_input_preparation_time": preparation,
                        "model_and_tool_wall_time": time.perf_counter() - started - preparation}}, structured=True)

    def description(self):
        return {**super().description(), "backend": self.backend, "session": self.backend + "_persistent",
            "history_owner": "harness", "history_policy": getattr(self, "history_policy", "full_no_truncation"),
            "max_output_tokens": self.max_output_tokens, "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort}

    def provenance(self):
        from .api_accounting import accounting
        return {**super().provenance(), "request_accounting": accounting(self), "backend": self.backend,
            "session": self.backend + "_persistent", "history_owner": "harness", "usage": self.usage,
            "transport_usage": self.transport_usage,
            "usage_coverage": {"attempted_requests": self.usage_requests,
                "reported_requests": self.usage_reported_requests,
                "unknown_usage_requests": self.usage_requests - self.usage_reported_requests,
                "complete": self.usage_requests > 0 and self.usage_requests == self.usage_reported_requests},
            "history_policy": getattr(self, "history_policy", "full_no_truncation"),
            "generation": {"max_output_tokens": self.max_output_tokens,
                           "temperature": self.temperature, "reasoning_effort": self.reasoning_effort}}

    def _save(self):
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / (self.backend + "_session.json")).write_text(json.dumps(self.provenance(), indent=2) + "\n")


class ChatCompletionsEpisodeSession(_APIEpisodeSession):
    """Chat Completions with explicit provider-specific generation fields."""

    backend = "openai_chat_completions"

    def __init__(self, *, provider="openai", chat_template_kwargs=None, history_text_turns=None,
                 json_schema_output=False, image_max_edge=None, sliding_window_tokens=None, **kwargs):
        if provider not in ("openai", "vllm", "compatible"):
            raise ValueError("Provider must be openai, vllm or compatible.")
        if chat_template_kwargs is not None and provider != "vllm":
            raise ValueError("chat_template_kwargs is only supported for provider=vllm.")
        super().__init__(**kwargs)
        self.provider = provider
        self.chat_template_kwargs = deepcopy(chat_template_kwargs)
        if history_text_turns is not None and (type(history_text_turns) is not int or history_text_turns < 0):
            raise ValueError("history_text_turns must be a nonnegative integer or None.")
        self.history_text_turns = history_text_turns
        if type(json_schema_output) is not bool:
            raise ValueError("json_schema_output must be a boolean.")
        self.json_schema_output = json_schema_output
        if image_max_edge is not None and (type(image_max_edge) is not int or image_max_edge <= 0):
            raise ValueError("image_max_edge must be a positive integer or None.")
        self.image_max_edge = image_max_edge
        if sliding_window_tokens is not None and (provider != 'vllm' or history_text_turns is not None
                or type(sliding_window_tokens) is not int or sliding_window_tokens <= self.max_output_tokens + 2048):
            raise ValueError('Sliding context requires vllm, full-turn history and room for output plus 2048 tokens.')
        self.sliding_window_tokens = sliding_window_tokens
        self.sliding_window_dropped_turns = 0
        self.history_policy = ("full_no_truncation" if history_text_turns is None else
                               f"diagnostic_last_{history_text_turns}_public_final_outputs")
        if sliding_window_tokens is not None:
            self.history_policy = 'sliding_complete_turns_with_pinned_initial_task'

    def prepare_request(self, request):
        request = super().prepare_request(request)
        if self.sliding_window_tokens is not None:
            request = replace(request, assembled_prompt=request.structured_prompt() +
                '\nSliding conversation window: the initial task and overview remain pinned. When needed, '
                'the oldest complete intermediate observation/decision/tool rounds are discarded. '
                'Current images and raw depth are unchanged. Older measurements describe earlier snapshots; '
                'do not assume omitted history is still available. No summary or inferred memory is inserted.')
        if self.history_text_turns is not None:
            notice = (f"\nDiagnostic conversation compression: only the last {self.history_text_turns} completed "
                "decisions' verbatim public final outputs are replayed. Older user prompts, images and depth-tool "
                "exchanges are omitted. No hidden state, answer or synthesized memory is supplied. Current native "
                "RGB, raw depth, calibration, action history and control limits are unchanged. This is a bounded-history "
                "diagnostic, not the full-history benchmark condition. Historical observations are not current measurements.")
            request = replace(request, assembled_prompt=request.structured_prompt() + notice)
        if self.image_max_edge is not None:
            mapping = [{"name": name, "native_shape": list(request.sensor_inputs.rgb_images()[name].shape),
                        "model_shape": list(rgb.shape), "transform": transform}
                       for name, rgb, _, transform in self.request_images(request)]
            notice = ("\nDiagnostic RGB compression: the following model image shapes supersede the attached-image "
                "display dimensions above. Native images, camera calibration and all depth arrays retain their original "
                "dimensions. No crop or field-of-view change is applied. To query raw depth from a model-image pixel, "
                "map pixel centers using u_native=(u_model+0.5)*native_width/model_width-0.5 and "
                "v_native=(v_model+0.5)*native_height/model_height-0.5, then use in-bounds nearest integer native pixels. "
                "Existing measured reference pixels and calibration projections are already in native coordinates. "
                "This is an explicitly reduced-resolution diagnostic. Image mapping: " + json.dumps(mapping))
            request = replace(request, assembled_prompt=request.structured_prompt() + notice)
        if self.json_schema_output:
            request = replace(request, assembled_prompt=request.structured_prompt() +
                "\nDiagnostic schema-constrained decision transport: return the required final JSON object as the "
                "arguments of the registered submit_decision function. That function only returns a policy decision; "
                "it cannot execute robot motion. The runner validates and executes decisions separately. Use the "
                "registered depth functions if needed, then submit_decision as the only call in the final reply. "
                "Do not invent a command function. Do not return prose or code fences instead of a submitted decision.")
        return request

    def request_images(self, request):
        images = super().request_images(request)
        if self.image_max_edge is None:
            return images
        projected = []
        for name, pixels, label, transform in images:
            height, width = pixels.shape[:2]
            scale = min(1., self.image_max_edge / max(height, width))
            if scale < 1.:
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
                pixels = np.asarray(Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS))
                transform = f"resize_lanczos_native_{width}x{height}_to_{size[0]}x{size[1]}"
            projected.append((name, pixels, label, transform))
        return projected

    def request_history(self):
        if self.history_text_turns is None:
            return deepcopy(self.history)
        finals = []
        for item in self.history:
            if item.get("role") != "assistant":
                continue
            calls = item.get("tool_calls") or []
            if not calls and isinstance(item.get("content"), str):
                finals.append(item)
            for call in calls:
                if self.json_schema_output and call.get("function", {}).get("name") == "submit_decision":
                    finals.append({"role": "assistant", "content": call["function"]["arguments"]})
        finals = finals[-self.history_text_turns:] if self.history_text_turns else []
        history = []
        for item in finals:
            history.extend([{"role": "user", "content":
                "Historical public decision output follows; its sensor statements refer to that earlier snapshot."},
                {"role": "assistant", "content": item["content"]}])
        return history

    def generation_options(self, request):
        options = {"max_completion_tokens" if self.provider == "openai" else "max_tokens": self.max_output_tokens}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            options["reasoning_effort"] = self.reasoning_effort
        if self.chat_template_kwargs is not None:
            options["chat_template_kwargs"] = deepcopy(self.chat_template_kwargs)
        return options

    async def _count_window_tokens(self, payload, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelError('Sliding-window tokenization timed out.')
        fields = ('model', 'messages', 'tools', 'tool_choice', 'chat_template_kwargs', 'parallel_tool_calls')
        body = {key: deepcopy(payload[key]) for key in fields if key in payload}
        body['add_generation_prompt'] = True
        url = self.base_url.rstrip('/').removesuffix('/v1') + '/tokenize'
        headers = {'Authorization': 'Bearer ' + self.api_key} if self.api_key else {}
        self.tokenization_calls += 1
        try:
            response = await asyncio.wait_for(asyncio.to_thread(requests.post, url,
                json=body, headers=headers, timeout=remaining), remaining)
            response.raise_for_status()
            value = response.json()
            count = value['count']
            if type(count) is not int or count < 0:
                raise ValueError('Invalid token count.')
            advertised = value.get('max_model_len', self.sliding_window_tokens)
            limit = min(self.sliding_window_tokens, advertised) if type(advertised) is int else self.sliding_window_tokens
            return count, limit
        except (requests.RequestException, ValueError, KeyError, asyncio.TimeoutError) as error:
            raise ModelError('Cannot verify sliding context with the serving tokenizer.') from error

    def _drop_oldest_window_turn(self, messages, reason, count=None):
        starts = [i for i, item in enumerate(messages) if item.get('role') == 'user' and not is_rgb_followup(item)]
        # Keep the complete initial turn and the entire in-progress tool chain.
        if len(starts) < 3:
            raise ModelError('Pinned initial task and current tool round exceed the sliding context budget.')
        del messages[starts[1]:starts[2]]
        self.sliding_window_dropped_turns += 1
        if self._input_logger is not None:
            self._input_logger({'at': timestamp(), 'source': 'sliding_window_eviction',
                'decision': self.turn_count + 1, 'reason': reason, 'input_tokens_before': count,
                'kept_user_turns': len(starts) - 1, 'dropped_complete_turns': self.sliding_window_dropped_turns,
                'initial_turn_pinned': True, 'current_tool_chain_preserved': True})

    async def _fit_sliding_window(self, payload, deadline):
        if self.sliding_window_tokens is None:
            return
        while True:
            count, limit = await self._count_window_tokens(payload, deadline)
            if count + self.max_output_tokens + 2048 <= limit:
                return
            self._drop_oldest_window_turn(payload['messages'], 'serving_token_budget', count)

    def description(self):
        return {**super().description(), "provider": self.provider,
                "chat_template_kwargs": self.chat_template_kwargs, "history_text_turns": self.history_text_turns,
                "json_schema_output": self.json_schema_output, "guided_decoding": self.json_schema_output,
                "image_max_edge": self.image_max_edge,
                "sliding_window_tokens": self.sliding_window_tokens,
                "sliding_window_dropped_turns": self.sliding_window_dropped_turns,
                "decision_transport": "schema_function" if self.json_schema_output else "final_text",
                "decision_output_function": "submit_decision" if self.json_schema_output else None}

    def provenance(self):
        return {**super().provenance(), "provider": self.provider,
                "chat_template_kwargs": self.chat_template_kwargs, "history_text_turns": self.history_text_turns,
                "json_schema_output": self.json_schema_output, "guided_decoding": self.json_schema_output,
                "image_max_edge": self.image_max_edge,
                "sliding_window_tokens": self.sliding_window_tokens,
                "sliding_window_dropped_turns": self.sliding_window_dropped_turns,
                "decision_transport": "schema_function" if self.json_schema_output else "final_text",
                "decision_output_function": "submit_decision" if self.json_schema_output else None}

    async def decide(self, request):
        self._retry_deadline_extension = 0.
        started, deadline = time.perf_counter(), time.monotonic() + self.timeout_s
        messages = self.request_history() + [{"role": "user", "content": self._content(request)}]
        payload = {"model": self.model, "messages": messages, **self.generation_options(request)}
        snapshot = DepthSnapshot.from_observation(request.sensor_inputs)
        payload["tools"] = (depth_functions() if snapshot.arrays else []) + [rgb_function()]
        if self.json_schema_output:
            payload.setdefault("tools", []).append({"type": "function", "function": {
                "name": "submit_decision", "description": "Return the next policy decision and public observation. "
                    "This records a decision only; the runner validates it before robot execution.",
                "parameters": request.structured_schema}})
            payload.update(tool_choice="required", parallel_tool_calls=False)
        preparation = time.perf_counter() - started
        usage, depth_count = {}, 0
        try:
            while True:
                await self._fit_sliding_window(payload, deadline + self._retry_deadline_extension)
                try:
                    data = await self._post("/chat/completions", payload, deadline)
                except ModelError as error:
                    if self.sliding_window_tokens is None or 'context_length_exceeded' not in str(error):
                        raise
                    self._drop_oldest_window_turn(messages, 'server_context_rejection')
                    continue
                self._add_usage(usage, data.get("usage") or {})
                choice = data["choices"][0]
                message = choice["message"]
                finish_reason = choice.get("finish_reason")
                if (finish_reason not in (None, "stop", "tool_calls") or message.get("refusal")
                        or message.get("role", "assistant") != "assistant"):
                    raise ModelError(f"API model failed to complete a final reply (finish_reason={finish_reason!r}).")
                calls = message.get("tool_calls") or []
                if finish_reason == "tool_calls" and not calls:
                    raise ModelError("API model returned no requested tool calls.")
                content = message.get("content")
                if content is not None:
                    content = final_text_only(content)
                if not calls:
                    if self.json_schema_output:
                        raise ModelError("Schema-constrained transport requires a submit_decision function call.")
                    if not isinstance(content, str):
                        raise ModelError("API model returned no final text.")
                    messages.append({"role": "assistant", "content": content})
                    return self._complete(request, messages, content, usage, depth_count, started, preparation)
                messages.append({"role": "assistant", "content": content, "tool_calls": deepcopy(calls)})
                decisions = [call for call in calls if call.get("function", {}).get("name") == "submit_decision"]
                if self.json_schema_output and decisions:
                    if len(calls) != 1 or decisions[0].get("type") != "function" or not decisions[0].get("id"):
                        raise ModelError("A submitted decision must be the only function call in its reply.")
                    raw = decisions[0]["function"]["arguments"]
                    if not isinstance(raw, str):
                        raise ModelError("A submitted decision must contain JSON arguments.")
                    messages.append({"role": "tool", "tool_call_id": decisions[0]["id"],
                        "content": "Decision returned to the runner; the next observation supplies execution feedback."})
                    self.record_tool_call("submit_decision")
                    return self._complete(request, messages, raw, usage, depth_count, started, preparation)
                rgb_messages = []
                for call in calls:
                    if call["type"] != "function":
                        raise ModelError("API model attempted an unauthorized tool operation.")
                    if call["function"]["name"] == RGB_TOOL:
                        result, url = await rgb_mcp_result(request.sensor_inputs,
                            json.loads(call["function"]["arguments"], object_pairs_hook=unique_json_object),
                            logger=self._input_logger, call_id=call["id"])
                        self.record_tool_call(RGB_TOOL)
                        if result.get("ok") is False:
                            self.record_tool_call(RGB_TOOL, status="failed")
                        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
                        if url is not None:
                            rgb_messages.append(rgb_followup(result, url))
                        continue
                    result = self._tool_result(snapshot, name=call["function"]["name"],
                        arguments=call["function"]["arguments"], call_id=call["id"])
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                    depth_count += 1
                messages.extend(rgb_messages)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            raise ModelError("API model returned an invalid response.") from error


class ResponsesEpisodeSession(_APIEpisodeSession):
    """Stateless Responses calls with complete client-owned output-item replay."""

    backend = "openai_responses"

    async def decide(self, request):
        self._retry_deadline_extension = 0.
        started, deadline = time.perf_counter(), time.monotonic() + self.timeout_s
        inputs = deepcopy(self.history) + [{"role": "user", "content": self._content(request, responses=True)}]
        payload = {"model": self.model, "input": inputs, "store": False,
                   "include": ["reasoning.encrypted_content"], "max_output_tokens": self.max_output_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        snapshot = DepthSnapshot.from_observation(request.sensor_inputs)
        payload["tools"] = [{"type": "function", **item["function"], "strict": False}
                            for item in ((depth_functions() if snapshot.arrays else []) + [rgb_function()])]
        preparation = time.perf_counter() - started
        usage, depth_count = {}, 0
        try:
            while True:
                data = await self._post("/responses", payload, deadline)
                self._add_usage(usage, data.get("usage") or {})
                if data.get("status") in ("failed", "incomplete", "cancelled", "queued", "in_progress"):
                    raise ModelError("API model failed to complete a final reply.")
                output = data["output"]
                if not isinstance(output, list):
                    raise ModelError("API model returned invalid output items.")
                # Preserve every replayable item, including opaque reasoning and phase.
                # These items never enter public logs or persisted provenance.
                inputs.extend(deepcopy(output))
                calls, texts, refusal = [], [], False
                for item in output:
                    kind = item["type"]
                    if kind == "function_call":
                        calls.append(item)
                    elif kind == "message":
                        if (item.get("status") == "incomplete"
                                or item.get("role", "assistant") != "assistant"):
                            raise ModelError("API model returned an incomplete message.")
                        for part in item["content"]:
                            if part["type"] == "refusal":
                                refusal = True
                            elif part["type"] == "output_text" and item.get("phase") != "commentary":
                                texts.append(final_text_only(part["text"]))
                    elif kind != "reasoning":
                        raise ModelError("API model attempted an unauthorized tool operation.")
                if refusal:
                    raise ModelError("API model refused the decision.")
                if not calls:
                    return self._complete(request, inputs, "".join(texts), usage, depth_count, started, preparation)
                rgb_messages = []
                for call in calls:
                    if call["name"] == RGB_TOOL:
                        result, url = await rgb_mcp_result(request.sensor_inputs,
                            json.loads(call["arguments"], object_pairs_hook=unique_json_object),
                            logger=self._input_logger, call_id=call["call_id"])
                        self.record_tool_call(RGB_TOOL)
                        if result.get("ok") is False:
                            self.record_tool_call(RGB_TOOL, status="failed")
                        inputs.append({"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps(result)})
                        if url is not None:
                            rgb_messages.append(rgb_followup(result, url, responses=True))
                        continue
                    result = self._tool_result(snapshot, name=call["name"],
                        arguments=call["arguments"], call_id=call["call_id"])
                    inputs.append({"type": "function_call_output", "call_id": call["call_id"], "output": result})
                    depth_count += 1
                inputs.extend(rgb_messages)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            raise ModelError("API model returned an invalid response.") from error
