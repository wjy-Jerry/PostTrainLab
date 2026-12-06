"""Validated tool calls and deterministic, case-local execution."""
import json
from dataclasses import dataclass

from jsonschema import Draft202012Validator

REFUSALS = ("missing_information", "unsupported")
RULES = (
    'You are a tool-use assistant. Emit one JSON object and no prose. '
    'To call a catalog tool emit {"tool":"name","arguments":{}} with the required arguments. '
    'For the final result emit {"answer":"result"} using the evidence from tool replies. '
    'If a tool reply supplies corrected arguments, retry the same tool with those arguments. '
    'For incomplete input emit {"refusal":"missing_information"}. '
    'For tasks outside the catalog emit {"refusal":"unsupported"}. '
    'Answer ordinary questions directly. Available tools follow.'
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key: {key}")
        obj[key] = value
    return obj


def _invalid_constant(value):
    raise ValueError(f"Non-JSON number: {value}")


def parse(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid_constant)


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def wire_schema(tools):
    variants = [object_schema({"answer": {"type": "string"}}),
                object_schema({"refusal": {"type": "string", "enum": list(REFUSALS)}})]
    for name, tool in tools.items():
        variants.append(object_schema({"tool": {"type": "string", "enum": [name]},
                                       "arguments": tool["schema"]}))
    return {"anyOf": variants}


def system_message(tools):
    return {"role": "system", "content": RULES + "\n" + canonical(tools)}


def as_message(action):
    return {"role": "assistant", "content": canonical(action)}


def observation(result):
    return {"role": "user", "content": "Tool observation: " + canonical(result)}


def valid(value, schema):
    return Draft202012Validator(schema).is_valid(value)


@dataclass(frozen=True)
class Turn:
    action: dict
    observation: dict | None


class Scenario:
    """Case-local fixture execution with exact typed arguments and ordered steps."""

    def __init__(self, case):
        self.case = case
        self.index = 0
        self.finished = False

    def execute(self, action):
        if self.finished:
            raise ValueError("Scenario already ended")
        if not valid(action, wire_schema(self.case["tools"])):
            raise ValueError("Action does not satisfy the catalog schema")
        want = self.case["turns"][self.index]
        if canonical(action) != canonical(want["action"]):
            raise ValueError("Action failed the scenario's independent task check")
        self.index += 1
        self.finished = self.index == len(self.case["turns"])
        return want.get("observation")
