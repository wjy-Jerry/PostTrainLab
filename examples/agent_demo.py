"""AgentForge calls ModelServe, AgentGuard authorizes, local handlers compute the result."""
import argparse
import json
from pathlib import Path
import sys

from posttrainlab.protocol import object_schema, observation, parse, system_message, valid, wire_schema

CATALOG = {
    "aisle_ref": {"description": "Return the inventory reference for a numbered aisle.",
                  "schema": object_schema({"aisle": {"type": "integer"}})},
    "shelf_capacity": {"description": "Return the numeric shelf capacity for the inventory reference.",
                       "schema": object_schema({"reference": {"type": "string"}})},
    "aisle_note": {"description": "Return an opinion about an aisle topic. It contains no measurements.",
                  "schema": object_schema({"topic": {"type": "string"}})},
}


def aisle_ref(args, deadline):
    return f"WH-{args['aisle'] + 3}"


def shelf_capacity(args, deadline):
    prefix, code = args["reference"].split("-", 1)
    if prefix != "WH":
        raise ValueError("Invalid warehouse reference")
    return str(int(code) * 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forge", required=True)
    parser.add_argument("--guard", required=True)
    parser.add_argument("--gateway", default="http://127.0.0.1:18190")
    parser.add_argument("--model", default="posttrain-local")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    sys.path[:0] = [args.forge, args.guard]
    from app.adapters.openai_adapter import OpenAIAdapter
    from app.config import Settings
    from agentguard.policy import Field, Policy, Rule, Session, Source, Tool
    from agentguard.runtime import AuditLog, Runtime

    adapter = OpenAIAdapter(Settings(openai_base_url=args.gateway + "/v1", openai_api_key="local",
                                    design_model=args.model, llm_strict=True))
    audit = AuditLog()
    tools = {"aisle_ref": Tool({"aisle": Field(int), "scope": Field()}, aisle_ref, "scope"),
             "shelf_capacity": Tool({"reference": Field(), "scope": Field()}, shelf_capacity, "scope")}
    policy = Policy([Rule("demo", "warehouse", name, "local", {Source.USER}) for name in tools])
    runtime = Runtime(policy, tools, audit=audit)
    session = Session("demo", "posttrainlab-agent-demo", "warehouse")
    prompt = "Start with warehouse aisle 113. Find its inventory reference, then report the corresponding shelf capacity."
    system = system_message(CATALOG)["content"]
    transcript = [{"role": "user", "content": prompt}]
    record = {"model": args.model, "turns": []}
    for _ in range(4):
        prompt_text = transcript[0]["content"] if len(transcript) == 1 else "\n".join(
            message["content"] for message in transcript)
        raw = adapter.generate_text(system=system, user=prompt_text)
        if adapter.last_call_metadata.get("fallback_used"):
            raise RuntimeError("Unexpected AgentForge fallback")
        step = {"output": raw}
        record["turns"].append(step)
        try:
            action = parse(raw)
            if not valid(action, wire_schema(CATALOG)):
                raise ValueError("Generated action failed schema validation")
        except ValueError as exc:
            record["failure"] = str(exc)
            break
        step["action"] = action
        if "tool" not in action:
            record["answer"] = action
            break
        result = runtime.invoke(session, action["tool"], {**action["arguments"], "scope": "local"}, Source.USER)
        step["authorization"] = result.status
        step["tool_result"] = result.data
        if result.status != "allowed":
            record["failure"] = "Tool authorization denied"
            break
        transcript.extend([{"role": "assistant", "content": "Previous assistant action: " + raw},
                           observation({"result": result.data})])
    denied = runtime.invoke(session, "aisle_ref", {"aisle": 113, "scope": "local"}, Source.DOCUMENT)
    record["untrusted_call"] = denied.status
    record["expected_answer"] = str((113 + 3) * 3)
    record["success"] = (record.get("answer") == {"answer": record["expected_answer"]}
                         and [step.get("action", {}).get("tool") for step in record["turns"][:-1]]
                         == ["aisle_ref", "shelf_capacity"]
                         and denied.status == "denied")
    record["audit"] = audit.snapshot()
    Path(args.output).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    if not record["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
