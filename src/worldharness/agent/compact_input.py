"""Factor public prompt definitions from measurements.

Use compact_prompt(resident, current) on an assembled static-prefix decision.
Run: python -m pytest -q tests/test_compact_input.py
"""
from copy import deepcopy
import json
import re


LABELS = (
    'Episode identity', 'Exact structured output contract', 'Current action capabilities',
    'Current action recovery context (action_context.recovery; null means absent)',
    'Authorized sensor observation', 'Current measured robot state',
    'Last execution feedback', 'Output validation feedback', 'Remaining decision budget',
)
FIXED_CONTEXT = {
    'parameterized_actions', 'feedback_semantics', 'frame', 'rotation_frame', 'steps',
    'trunk_height_range_m', 'trunk_height_range_reference', 'working_arm',
    'answer_declarations_available', 'decision_note_available', 'terminal_qa_only',
    'simulation_clock_semantics',
}
GEOMETRY_DEFINITIONS = {'name', 'frame', 'source', 'image_size', 'intrinsics',
                        'depth_semantics', 'optical_axes', 'grasp_reference'}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':'))


def split_sections(prompt):
    """Read the assembler's labeled public JSON sections, retaining their prose."""
    sections, prose = {}, {}
    pattern = re.compile(r'(?m)^(' + '|'.join(re.escape(s) for s in LABELS) + r'):\n')
    matches = list(pattern.finditer(prompt))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(prompt)
        text = prompt[match.end():end]
        value, consumed = json.JSONDecoder().raw_decode(text)
        sections[match[1]] = value
        prose[match[1]] = text[consumed:].strip()
    return sections, prose


def _robot_state(state):
    if state is None:
        return None, {}
    state = deepcopy(state)
    definitions = {}
    for key in ('sources', 'frame', 'gripper_closed_width_m', 'gripper_open_width_m'):
        if key in state:
            definitions[key] = state.pop(key)
    for key in ('ee_pose', 'base_pose'):
        pose = state.get(key)
        if isinstance(pose, dict):
            definitions[key] = {k: pose.pop(k) for k in ('frame', 'source') if k in pose}
    right = state.get('right_arm')
    if isinstance(right, dict):
        right, right_definitions = _robot_state(right)
        state['right_arm'] = right
        definitions['right_arm'] = right_definitions
        # Shared trunk measurements are already present in the top-level state.
        for key in ('trunk_height_m', 'trunk_control_height_m', 'trunk_joint_positions_rad'):
            if key in right and right[key] == state.get(key):
                del right[key]
    return state, definitions


def factor_sections(sections, prose):
    """Return fixed public definitions and lossless current numeric measurements."""
    sections = deepcopy(sections)
    capabilities = sections['Current action capabilities']
    context = capabilities.pop('action_context')
    fixed_context = {k: context.pop(k) for k in list(context) if k in FIXED_CONTEXT}
    parameterized = fixed_context.get('parameterized_actions', {})
    # Retain one complete action-bound table, including DONE.
    parameterized.pop('bounds_by_action', None)
    contract = sections['Exact structured output contract']
    schema = contract.get('response_schema') or contract['validation_schema']
    definitions = {'capabilities': capabilities, 'action_context': fixed_context,
                   'output_schema': schema}
    observation = sections['Authorized sensor observation']
    definitions['observation_config'] = observation.pop('observation_config', {})
    definitions['image_formats'] = {
        name: {k: v for k, v in row.items() if k != 'sha256'}
        for name, row in observation.pop('images', {}).items()}
    definitions['sensor_formats'] = {
        name: {k: v for k, v in row.items() if k != 'sha256'} if row else None
        for name, row in observation.pop('sensors', {}).items()}
    definitions['camera_calibration'] = {}
    for name, geometry in observation.get('camera_geometry', {}).items():
        definitions['camera_calibration'][name] = {
            k: geometry.pop(k) for k in list(geometry) if k in GEOMETRY_DEFINITIONS}
    for row in observation.get('camera_mounting_measurements', {}).values():
        # Origin and optical forward axis repeat camera_to_base exactly.
        for key in ('camera_origin_base_m', 'optical_forward_axis_base'):
            row.pop(key, None)
        row.pop('frame', None)
        row.pop('position_unit', None)
    depth = observation.get('raw_metric_depth', {})
    definitions['depth_access'] = {k: depth.pop(k) for k in list(depth)
                                   if k not in ('snapshot_id', 'captured_at')}
    for row in definitions['depth_access'].get('sensors', {}).values():
        if isinstance(row, dict):
            row.pop('sha256', None)
    overview = observation.pop('initial_overview', None)
    if overview is not None:
        definitions['initial_overview'] = overview
    for row in observation.get('attached_images_in_order', []):
        for key in ('label', 'shape', 'transform', 'sha256'):
            row.pop(key, None)
    state = sections['Current measured robot state']
    state['robot_state'], definitions['robot_state'] = _robot_state(state['robot_state'])
    current = {
        'episode_id': sections.get('Episode identity'),
        'observation': observation, 'state': state, 'action_context': context,
        'recovery': sections.get(LABELS[3]),
        'execution_feedback': sections.get('Last execution feedback'),
        'validation_feedback': sections.get('Output validation feedback'),
        'remaining_decisions': sections.get('Remaining decision budget'),
    }
    instructions = prose.get('Exact structured output contract', '')
    suffix = prose.get('Remaining decision budget', '')
    return definitions, current, instructions, suffix


def round_measurements(value, decimals):
    if isinstance(value, float):
        return round(value, decimals)
    if isinstance(value, list):
        return [round_measurements(v, decimals) for v in value]
    if isinstance(value, dict):
        return {k: round_measurements(v, 2 if k in ('simulation_clock', 'simulation_time_s') else decimals)
                for k, v in value.items()}
    return value


def compact_prompt(resident, prompt, *, measurement_decimals=None):
    sections, prose = split_sections(prompt)
    definitions, current, instructions, suffix = factor_sections(sections, prose)
    # Remove the identical right-arm paragraph repeated in robot/action components.
    paragraphs = list(dict.fromkeys(resident.split('\n\n')))
    resident = '\n\n'.join(paragraphs).replace(
        'Current action capabilities and limits are supplied in the current decision message.',
        'Action capabilities and limits are in the public input definitions below.').replace(
        'Full numeric calibration and mounting measurements are supplied dynamically;',
        'Fixed calibration is below; current camera poses and mounting measurements accompany each decision;')
    resident += ('\n\nPublic input definitions:\n' + dumps(definitions)
        + '\nCamera mounting units are metres in robot_base. Camera origin and forward axis '
        'are the translation and third rotation column of camera_to_base. Shared right-arm '
        'trunk readings are omitted when equal to the top-level readings. Image/depth hashes '
        'remain in experiment artifacts; snapshot identities identify current measurements.\n'
        + instructions)
    prompt = 'Current decision:\n' + dumps(current)
    if measurement_decimals is not None:
        resident += (f'\nCurrent numeric measurements are displayed to {measurement_decimals} decimal '
                     'places; simulation time uses two. Action bounds, fixed calibration and raw depth '
                     'tool readings retain their original precision.')
        prompt = 'Current decision:\n' + dumps(round_measurements(current, measurement_decimals))
    if suffix:
        prompt += '\n' + suffix
    return resident, prompt
