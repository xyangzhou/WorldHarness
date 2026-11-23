"""Shared context and tool policies. Run through `wia eval --config FILE`."""
from copy import copy, deepcopy
from dataclasses import replace
from worldharness.resources import ROOT
import json
import sys
import time

from worldharness.core.agent.api_sessions import ChatCompletionsEpisodeSession
from worldharness.core.agent.decision import ModelError
from .episode_notes import NOTE_PROMPT, NOTE_WRITE_CHARACTERS, save_note
from .historical_images import HISTORY_IMAGE_TOOL, historical_image_tool, register_current_images, read_historical_image


class InvalidOutputDecision(ModelError):
    """A completed but invalid model response that consumes one decision without motion."""


class InvalidToolDecision(InvalidOutputDecision):
    """A model-authored tool error that consumes one decision without robot motion."""


class ContextChatSession(ChatCompletionsEpisodeSession):
    """Apply client-owned context policies independently of the HTTP endpoint."""

    log_prefix = "api"

    def __init__(self, *, current_sensors_only=False, history_policy=None, history_recent_moves=None, max_perception_rounds=None, cache_policy=None, prompt_layout='legacy', measurement_decimals=None, camera_policy='default', **kwargs):
        self.prompt_layout = prompt_layout
        self.measurement_decimals = measurement_decimals
        self.camera_policy = camera_policy
        self.cache_policy = deepcopy(cache_policy)
        mode = history_policy or ("current_sensors_full_text" if current_sensors_only else None)
        self.recent_notes = mode in ("current_sensors_recent2_notes", "current_sensors_last_result_notes")
        self.max_perception_rounds = (4 if max_perception_rounds is None else max_perception_rounds) if self.recent_notes else None
        self._perception_rounds = 0
        self._perception_notice_round = 0
        self._perception_prompt = ((ROOT / 'prompts/tools/perception_budget.md').read_text()
            .format(max_rounds=self.max_perception_rounds)) if self.recent_notes else ''
        self._recent_turns = []
        self._global_context = None
        self._terminal_qa_format_prompt = (ROOT / 'prompts/terminal_qa_v1/output_format.txt').read_text()
        self._initial_image_message = None
        self._notes = []
        self._note_chars = 0
        self._note_budget_decision = None
        self._last_note_receipt = None
        self.state_only = mode == "worldharness_state"
        self.history_recent_moves = 3 if history_recent_moves is None else history_recent_moves
        current_sensors_only = mode == "current_sensors_full_text" or self.recent_notes
        window = kwargs.pop('sliding_window_tokens', None)
        super().__init__(**kwargs)
        if window is not None:
            if self.provider != 'vllm':
                raise ValueError('Sliding windows require serving-tokenizer counts; local token estimation is disabled.')
            if type(window) is not int or window <= self.max_output_tokens + 2048 or self.history_text_turns is not None:
                raise ValueError('Sliding context requires full-turn history and room for output plus 2048 tokens.')
            self.sliding_window_tokens = window
            self.history_policy = 'sliding_complete_turns_with_pinned_initial_task'
        if self.recent_notes or self.state_only:
            self.assembler = copy(self.assembler)
            self.assembler.cache_prefix_layout = True
            self.assembler.prompt_layout = prompt_layout
            self.assembler.measurement_decimals = measurement_decimals
            self.assembler.camera_policy = camera_policy
        self.current_sensors_only = current_sensors_only
        if self.state_only:
            self.history_policy = "worldharness_state"
        self.invalid_decision_consumes_step = True
        self._reasoning_by_index = {}
        self._history_images = {}
        self._history_storage = None
        self._historical_rgb_prompt = (ROOT / "prompts/tools/historical_rgb.md").read_text() if current_sensors_only else ""
        if current_sensors_only:
            if self.history_text_turns is not None or self.sliding_window_tokens is not None:
                raise ValueError('Current sensors require complete textual history.')
            self.history_policy = ('current_sensors_last_result_notes' if self.recent_notes else
                                   'current_sensors_full_text_and_returned_reasoning')

    async def close(self):
        try:
            await super().close()
        finally:
            if self._history_storage is not None:
                self._history_storage.cleanup()
                self._history_storage = None
            self._history_images.clear()

    def description(self):
        return {**super().description(), 'prompt_layout': self.prompt_layout,
                'measurement_decimals': self.measurement_decimals, 'camera_policy': self.camera_policy,
                'cache_policy': deepcopy(self.cache_policy), 'invalid_decision_policy': 'consume_step_and_feedback',
                'empty_final_response_policy': 'consume_step_and_feedback_v1',
                'cache_prompt_layout': ('static_notes_prefix_v2' if self.recent_notes else
                                        'static_prefix_v2' if self.state_only else 'legacy'),
                'history_recent_moves': self.history_recent_moves if self.state_only else None,
                'history_completed_turns': 1 if self.recent_notes else None,
                'history_projection': 'all_saved_notes_and_previous_public_result' if self.recent_notes else None,
                'max_perception_rounds': self.max_perception_rounds,
                'note_write_characters_per_decision': NOTE_WRITE_CHARACTERS if self.recent_notes else None,
                'note_transport': 'optional_decision_field_v1' if self.recent_notes else None,
                }

    def provenance(self):
        return {**super().provenance(), 'measurement_decimals': self.measurement_decimals,
                'camera_policy': self.camera_policy, 'cache_policy': deepcopy(self.cache_policy), 'invalid_decision_policy': 'consume_step_and_feedback',
                'empty_final_response_policy': 'consume_step_and_feedback_v1',
                'cache_prompt_layout': ('static_notes_prefix_v2' if self.recent_notes else
                                        'static_prefix_v2' if self.state_only else 'legacy'),
                'history_recent_moves': self.history_recent_moves if self.state_only else None,
                'history_completed_turns': 1 if self.recent_notes else None,
                'history_projection': 'all_saved_notes_and_previous_public_result' if self.recent_notes else None,
                'max_perception_rounds': self.max_perception_rounds,
                'note_write_characters_per_decision': NOTE_WRITE_CHARACTERS if self.recent_notes else None,
                'note_transport': 'optional_decision_field_v1' if self.recent_notes else None,
                }

    async def decide(self, request):
        if self.current_sensors_only:
            register_current_images(self, request)
        if self.recent_notes:
            self._perception_rounds = 0
            self._perception_notice_round = 0
            self._reasoning_by_index.clear()
            if self._note_budget_decision != request.decision_step:
                self._note_chars = 0
                self._note_budget_decision = request.decision_step
            self._turn_start = len(self.request_history())
        self._decision_usage = {}
        self._last_transport_payload = self._last_transport_response = None
        try:
            return await super().decide(request)
        except ModelError as error:
            empty_final = str(error) == 'API model returned no final text.'
            if not empty_final and not str(error).startswith(('API model attempted an unauthorized tool operation',
                                           'API model attempted an unauthorized tool operation.',
                                           'API model returned invalid tool arguments.')):
                raise
            if self._last_transport_response is None:
                raise
            response = self._last_transport_response
            message = response['choices'][0]['message']
            calls = message.get('tool_calls') or []
            if (empty_final and calls) or (not empty_final and not calls) or any(not isinstance(c.get('id'), str) for c in calls):
                raise
            feedback = (str(error) + ' This invalid decision consumed one step. No robot action was executed. '
                'Return the required action JSON as final text. Correct the decision on the next step.')
            history = deepcopy(self._last_transport_payload['messages'])
            if empty_final:
                # No fabricated assistant output or empty message is replayed. Raw receipts remain intact.
                history.append({'role': 'user', 'content': 'Validation feedback: ' + feedback})
            else:
                history.append({k: deepcopy(message[k]) for k in
                    ('role', 'content', 'tool_calls', 'reasoning', 'reasoning_content', 'reasoning_details') if k in message})
                history[-1].setdefault('role', 'assistant')
            for call in calls:
                history.append({'role': 'tool', 'tool_call_id': call['id'],
                    'content': json.dumps({'ok': False, 'error': feedback})})
            self._restore_reasoning(history)
            self._retain_recent_turn(history, rejection_feedback=feedback if empty_final else None)
            self.history = history
            self.turn_count += 1
            self.sensor_ids.append(request.sensor_inputs.snapshot_id)
            self.canonical_ids.append(request.observation.snapshot_id)
            self._add_usage(self.usage, self._decision_usage)
            self._save()
            error_type = InvalidOutputDecision if empty_final else InvalidToolDecision
            raise error_type(feedback) from error

    def prepare_request(self, request):
        if self.recent_notes:
            request = replace(request, action_context={**(request.action_context or {}),
                'decision_note_available': True})
        if self.state_only or self.recent_notes:
            actions = request.observation.action_history
            count = 1 if self.recent_notes else self.history_recent_moves
            request = replace(request, observation=replace(request.observation,
                action_history=actions[-count:] if count else ()))
        request = super().prepare_request(request)
        if getattr(self, 'terminal_qa_spec', None):
            request = replace(request, resident_prompt=request.resident_prompt + '\n' + self._terminal_qa_format_prompt)
        if self.state_only:
            prompt = request.structured_prompt()
            self._global_context = {'role': 'system', 'content': request.resident_prompt}
            request = replace(request, assembled_prompt=prompt +
                f"\nHistory policy: fresh current-state request with at most {self.history_recent_moves} recent executed actions. "
                "Prior conversation, reasoning, images and tool results are not replayed. "
                "Use current observations and execution feedback; no historical RGB recall tool is available.")
        if self.recent_notes:
            schema = request.structured_schema or request.schema or {}
            required = schema.get('required', [])
            self._final_output_reminder = (
                'Finish with one JSON object as final text, not a tool call or Markdown. '
                + ('Include every required top-level field: ' + ', '.join(required) + '. ' if required else '')
                + ('Use answer=null, arrived_rooms=[], survey_complete=false when unused. '
                   if {'answer', 'arrived_rooms', 'survey_complete'} <= set(required) else '')
                + 'Use the exact output schema and current action bounds. '
                'Call read_historical_rgb separately from current RGB/depth tools; '
                'do not combine these groups in one response.')
            self._global_context = {'role': 'system', 'content': request.resident_prompt +
                    '\nHistory policy: only the immediately previous final public decision result is replayed. '
                    'Historical observation prompts, images, tool exchanges and reasoning are omitted. Earlier information is unavailable unless '
                    'saved in the note field. Current observations and tool results remain available.\n' +
                    NOTE_PROMPT + '\n' + self._historical_rgb_prompt + '\n' + self._perception_prompt}
            request = replace(request, assembled_prompt=request.structured_prompt() +
                f'\nCurrent decision index: {request.decision_step}. Use the optional note field for persistent notes; '
                'only the previous final decision result remains in context; execution feedback is in the current observation. Historical RGB can be recalled by decision index. '
                f'The perception budget resets for this decision: {self.max_perception_rounds} rounds available. '
                + self._final_output_reminder
                + ('\nMost recent note save receipt: ' + json.dumps(self._last_note_receipt)
                   + ' This decision has a fresh 128-character allowance.' if self._last_note_receipt else ''))
        elif self.current_sensors_only:
            request = replace(request, assembled_prompt=request.structured_prompt() +
                '\nHistory policy: all prior text and returned reasoning are retained, but prior image '
                'attachments and depth-tool measurements are omitted. Historical image labels and '
                'sensor statements describe past observations, not attachments available now. '
                'Current-step images, measurements, and depth tools remain available unchanged. '
                'Use read_historical_rgb(decision_step, camera) to inspect a previously delivered image on demand. '
                'Recalled images are historical evidence and are omitted again next decision.'
                + f' Current decision index: {request.decision_step}; only earlier decisions may be recalled.'
                + ('\n\n' + self._historical_rgb_prompt if self.turn_count == 0 else ''))
        if self.recent_notes and self._initial_image_message is None:
            from .terminal_qa import image_message
            self._initial_image_message = image_message(request.sensor_inputs, initial=True,
                max_edge=self.image_max_edge)
        return request

    def request_images(self, request):
        images = super().request_images(request)
        if self.camera_policy == 'all_mounted':
            from worldharness.core.agent.image_inputs import image_inputs
            from .visual_input import resize_rgb
            images = []
            for name, pixels, label, transform in image_inputs(request.sensor_inputs, include_initial_overview=True):
                if name == 'initial_overview_rgb' and self.turn_count != 0:
                    continue
                pixels, transform = resize_rgb(pixels, transform, self.image_max_edge)
                images.append((name, pixels, label, transform))
        return ([row for row in images if row[0] != 'initial_overview_rgb']
                if self.recent_notes else images)

    def memory_prefix(self):
        """Stable instructions/image followed by verbatim append-only note records."""
        from .terminal_qa import note_messages
        prefix = [deepcopy(self._global_context)] if self._global_context else []
        if self._initial_image_message:
            prefix.append(deepcopy(self._initial_image_message))
        return prefix + note_messages(self._notes)

    def request_history(self):
        if self.state_only:
            return [deepcopy(self._global_context)] if self._global_context else []
        if self.recent_notes:
            history = self.memory_prefix()
            history.extend(deepcopy(item) for turn in self._recent_turns for item in turn)
            return history
        else:
            history = super().request_history()
        if not self.current_sensors_only:
            return history
        depth_ids = {call['id'] for item in history for call in item.get('tool_calls', [])
                     if call.get('function', {}).get('name') in {'read_depth_pixels', 'read_depth_region'}}
        for item in history:
            if isinstance(item.get('content'), list):
                item['content'] = [part for part in item['content']
                                   if part.get('type') not in {'image_url', 'input_image', 'image'}]
                if not item['content']:
                    item['content'] = '[Historical image attachment omitted.]'
            if item.get('role') == 'tool' and item.get('tool_call_id') in depth_ids:
                item['content'] = '[Historical depth measurement omitted; query current-step depth if needed.]'
        return history

    def _restore_reasoning(self, messages):
        if self.current_sensors_only:
            for index, fields in self._reasoning_by_index.items():
                if index < len(messages) and messages[index].get('role') == 'assistant':
                    messages[index].update(deepcopy(fields))

    def accept_normalized_output(self, normalized_output):
        """Keep the accepted public result in bounded replay; raw API logs stay unchanged."""
        if self.recent_notes and self._recent_turns:
            self._recent_turns[-1][-1]['content'] = self._without_note(normalized_output)

    @staticmethod
    def _without_note(content):
        """Notes have their own saved prefix; do not replay unsaved tails or duplicate them."""
        try:
            payload = json.loads(content)
        except (ValueError, TypeError):
            return content
        if isinstance(payload, dict) and 'note' in payload:
            payload.pop('note')
            return json.dumps(payload, ensure_ascii=False)
        return content

    def accept_decision_note(self, text):
        """Called by the runner only after validating the complete command."""
        if self.recent_notes:
            self._last_note_receipt = save_note(self, text)
            return self._last_note_receipt

    def _retain_recent_turn(self, history, *, rejection_feedback=None):
        if self.recent_notes:
            current = history[self._turn_start:]
            final = next((item for item in reversed(current)
                          if item.get('role') == 'assistant' and not item.get('tool_calls')
                          and isinstance(item.get('content'), str)), None)
            if final is not None and rejection_feedback is None:
                result = self._without_note(final['content'])
            else:
                result = json.dumps({'decision_status': 'rejected',
                    'robot_action_executed': False,
                    'feedback': rejection_feedback or ('Previous decision requested an unauthorized or invalid tool. '
                                'Use current execution/validation feedback to correct the next decision.')})
            self._recent_turns = [[
                {'role': 'user', 'content': 'Previous decision result only. This is historical output; '
                    'current measured execution feedback determines whether the action succeeded.'},
                {'role': 'assistant', 'content': result}]]

    def _complete(self, request, history, *args):
        self._restore_reasoning(history)
        self._retain_recent_turn(history)
        return super()._complete(request, history, *args)

    def _configure_transport_payload(self, payload):
        """Transport adapters may add wire-only options without changing policy."""

    def _validate_transport_response(self, payload, data):
        """Transport adapters may validate routing receipts."""

    async def wait_for_operator(self):
        from worldharness.agent.bench_control import wait_if_paused, wait_for_request_release
        seconds = await wait_for_request_release()
        return seconds + await wait_if_paused('before_api_request')

    async def pause_on_rate_limit(self, response, *, boundary):
        """Keep the current request pending until the operator explicitly resumes."""
        from worldharness.agent.bench_control import control_directory, wait_if_paused
        from datetime import datetime, timezone
        import os
        directory = control_directory()
        if directory is None:
            return False
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'pause.request').touch()
        body = getattr(response, 'text', '')
        if self.api_key:
            body = body.replace(self.api_key, '[REDACTED]')
        record = {'at': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
                  'model': self.model, 'boundary': boundary, 'http_status': 429,
                  'retry_after': (getattr(response, 'headers', {}) or {}).get('retry-after'),
                  'error_body': body[:16000], 'request_index': self.usage_requests,
                  'resume_policy': 'explicit_operator_resume_same_request'}
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / 'rate_limit_pauses.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        await wait_if_paused(boundary)
        return True

    async def _send_payload(self, endpoint, payload, deadline):
        return await super()._post(endpoint, payload, deadline)

    async def _post(self, endpoint, payload, deadline):
        original_payload = payload
        perception_names = {'read_depth_pixels', 'read_depth_region', 'read_rgb_camera', HISTORY_IMAGE_TOOL}
        exhausted = self.recent_notes and self._perception_rounds >= self.max_perception_rounds
        if self.recent_notes and self._perception_rounds != self._perception_notice_round:
            remaining = max(0, self.max_perception_rounds - self._perception_rounds)
            payload['messages'].append({'role': 'user', 'content':
                f'Decision {self._current_decision_step}: perception rounds remaining '
                f'{remaining}/{self.max_perception_rounds}. '
                + (('Perception round budget exhausted. Perception tools are disabled. '
                    if getattr(self, 'cache_strategy', None) or getattr(self, 'preserve_tool_schemas', False) else
                    'Perception round budget exhausted. Perception tools have been removed. ') +
                   'Use the evidence already available and include any note in your final JSON. ' if exhausted else
                   'Batch compatible measurements; stop querying as soon as you can choose an action. ')
                + self._final_output_reminder})
            self._perception_notice_round = self._perception_rounds
        self._restore_reasoning(payload['messages'])
        payload = deepcopy(payload)
        if self.current_sensors_only and hasattr(self, '_current_decision_step'):
            if not any(t.get('function', {}).get('name') == HISTORY_IMAGE_TOOL for t in payload.get('tools', [])):
                payload.setdefault('tools', []).append(historical_image_tool())
        # Opt-in caching keeps schemas stable; the execution gate below enforces permissions.
        if getattr(self, 'cache_strategy', None) == 'stable_prefix_v1' or getattr(self, 'preserve_tool_schemas', False):
            if self._cache_tools is None:
                self._cache_tools = deepcopy(sorted(payload.get('tools', []), key=lambda t: t['function']['name']))
            payload['tools'] = deepcopy(self._cache_tools)
            payload['tool_choice'] = 'none' if exhausted else 'auto'
        elif 'tools' in payload:
            payload['tools'] = sorted(
                (t for t in payload['tools'] if not exhausted or t['function']['name'] not in perception_names),
                key=lambda t: t['function']['name'])
        self.output.mkdir(parents=True, exist_ok=True)
        # Chat endpoints reject an empty tools array after perception is exhausted.
        if payload.get('tools') == []:
            payload.pop('tools')
            payload.pop('tool_choice', None)
            payload.pop('parallel_tool_calls', None)
        self._configure_transport_payload(payload)
        images = sum(part.get('type') in {'image_url', 'input_image', 'image'}
                     for item in payload['messages'] if isinstance(item.get('content'), list)
                     for part in item['content'])
        prefix = (payload['messages'][0].get('content', '')
                  if payload['messages'] and payload['messages'][0]['role'] == 'system' else '')
        catalog = json.dumps(payload.get('tools', []), sort_keys=True, ensure_ascii=False)
        with (self.output / f'{self.log_prefix}_requests.jsonl').open('a') as log:
            log.write(json.dumps({'decision': self.turn_count + 1, 'history_policy': self.history_policy,
                'system_prefix_bytes': len(prefix.encode('utf-8')) if isinstance(prefix, str) else None,
                'request_bytes': len(json.dumps(payload, allow_nan=False).encode('utf-8')),
                'perception_rounds_used': self._perception_rounds,
                'max_perception_rounds': self.max_perception_rounds,
                'available_tools': [t['function']['name'] for t in payload.get('tools', [])],
                'image_count': images, 'message_count': len(payload['messages']),
                'reasoning_messages': sum(any(k in m for k in ('reasoning', 'reasoning_content', 'reasoning_details'))
                                          for m in payload['messages'])}) + '\n')
        try:
            started = time.monotonic()
            data = await self._send_payload(endpoint, payload, deadline)
        except ModelError as error:
            response = getattr(error.__cause__, 'response', None)
            body = getattr(response, 'text', '')
            if self.api_key:
                body = body.replace(self.api_key, '[REDACTED]')
            with (self.output / f'{self.log_prefix}_errors.jsonl').open('a') as log:
                log.write(json.dumps({'decision': self.turn_count + 1, 'error': str(error),
                    'http_status': getattr(response, 'status_code', None), 'body': body[:16000]}) + '\n')
            raise
        from worldharness.agent.telemetry import receipt, totals, format_totals
        billing = receipt(data.get('usage'), model=self.model, decision=self.turn_count + 1,
                          seconds=time.monotonic() - started)
        print(f"[api decision={self.turn_count + 1} {billing['seconds']:.1f}s] " +
              format_totals(totals([billing])), file=sys.stderr, flush=True)
        self._last_transport_payload = deepcopy(payload)
        self._last_transport_response = deepcopy(data)
        if hasattr(self, '_decision_usage'):
            self._add_usage(self._decision_usage, data.get('usage') or {})
        message = (data.get('choices') or [{}])[0].get('message', {})
        if self.current_sensors_only:
            self._reasoning_by_index[len(payload['messages'])] = {
                key: deepcopy(message[key]) for key in ('reasoning', 'reasoning_content', 'reasoning_details')
                if key in message}
        with (self.output / f'{self.log_prefix}_assistant_messages.jsonl').open('a') as log:
            log.write(json.dumps({'decision': self.turn_count + 1,
                    'message_index': len(payload['messages']), 'message': message}) + '\n')
        self._validate_transport_response(payload, data)
        # Validate the complete tool batch before even read-only tools run.
        allowed = {tool.get('function', {}).get('name') for tool in payload.get('tools', [])}
        if exhausted:
            allowed -= perception_names
        for call in message.get('tool_calls') or []:
            function = call.get('function', {})
            if call.get('type') != 'function' or function.get('name') not in allowed:
                self.record_tool_call(function.get('name', 'invalid_name'), status='rejected')
                if exhausted and function.get('name') in perception_names:
                    raise ModelError('API model attempted an unauthorized tool operation. '
                        f'Perception budget exhausted ({self.max_perception_rounds}/{self.max_perception_rounds} rounds); '
                        f'{function["name"]} is unavailable until the next decision. '
                        'Submit final action JSON using the evidence already available.')
                raise ModelError('API model attempted an unauthorized tool operation. '
                    f'Unregistered tool: {function.get("name")!r}. '
                    'Robot commands belong in final JSON text, not in a command tool call.')
            try:
                from worldharness.core.action_compiler import unique_json_object
                arguments = json.loads(function['arguments'], object_pairs_hook=unique_json_object)
                if not isinstance(arguments, dict):
                    raise ValueError('Tool arguments must be an object.')
            except (ValueError, TypeError, KeyError):
                self.record_tool_call(function.get('name', 'invalid_name'), status='rejected')
                raise ModelError('API model returned invalid tool arguments. '
                    f'{function.get("name")}: arguments must be a JSON object without duplicate keys.')
        calls = message.get('tool_calls') or []
        if self.recent_notes and any(c.get('function', {}).get('name') in perception_names for c in calls):
            self._perception_rounds += 1
        historical = [c for c in calls if c.get('function', {}).get('name') == HISTORY_IMAGE_TOOL]
        if historical:
            if len(historical) != len(calls):
                raise ModelError('API model returned invalid tool arguments. '
                    'Mixed tool groups are not allowed in one response: read_historical_rgb '
                    'must be called separately from read_rgb_camera/read_depth_pixels/read_depth_region. '
                    'Send only one group per response; no tool in this mixed batch was executed.')
            messages = payload['messages']
            assistant = {k: deepcopy(message[k]) for k in
                ('role', 'content', 'tool_calls', 'reasoning', 'reasoning_content', 'reasoning_details') if k in message}
            assistant.setdefault('role', 'assistant')
            messages.append(assistant)
            images = []
            for call in historical:
                result, url = read_historical_image(self, json.loads(call['function']['arguments']))
                self.record_tool_call(call['function']['name'])
                if result.get('ok') is False:
                    self.record_tool_call(call['function']['name'], status='failed')
                messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result)})
                if url is not None:
                    images.append({'role': 'user', 'content': [
                        {'type': 'text', 'text': 'Requested historical RGB: ' + json.dumps(result)},
                        {'type': 'image_url', 'image_url': {'url': url}}]})
                with (self.output / 'historical_image_reads.jsonl').open('a') as log:
                    log.write(json.dumps({'decision': self._current_decision_step, 'arguments':
                        json.loads(call['function']['arguments']), 'result': result}) + '\n')
            messages.extend(images)
            original_payload['messages'][:] = messages
            next_data = await self._post(endpoint, original_payload, deadline)
            usage = deepcopy(data.get('usage') or {})
            self._add_usage(usage, next_data.get('usage') or {})
            next_data = deepcopy(next_data)
            next_data['usage'] = usage
            return next_data
        return data
