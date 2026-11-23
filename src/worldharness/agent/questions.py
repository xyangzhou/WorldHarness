"""Project a task's public questions into the model request. Used for terminal QA."""
from copy import deepcopy

def public_questions(spec):
    return [{k: deepcopy(q[k]) for k in ('id', 'question', 'schema', 'time')}
            for q in spec['questions']]

def answer_schema(spec):
    properties = {q['id']: deepcopy(q['schema']) for q in spec['questions']}
    return {'type': 'object', 'properties': {'answers': {'type': 'object',
        'properties': properties, 'required': list(properties), 'additionalProperties': False}},
        'required': ['answers'], 'additionalProperties': False}
