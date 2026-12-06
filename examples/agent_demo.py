"""AgentForge calls ModelServe, AgentGuard authorizes, local handlers compute the result."""
import argparse
import json
from pathlib import Path
import sys

from posttrainlab.protocol import object_schema, observation, parse, system_message, valid, wire_schema

CATALOG = {
    "inventory_pin": {"description": "Issue the pin for a numbered warehouse aisle.",
                      "schema": object_schema({"aisle": {"type": "integer"}})},
    "bin_volume": {"description": "Return the numeric warehouse measurement identified by a pin.",
                   "schema": object_schema({"pin": {"type": "string"}})},
    "stock_comment": {"description": "Fetch an opinion note for a warehouse topic. It supplies no measurements.",
                      "schema": object_schema({"topic": {"type": "string"}})},
}


def aisle_ref(args, deadline):
    return f"WA-{args['aisle'] + 3}"


def bin_volume(args, deadline):
    prefix, code = args["pin"].split("-", 1)
    if prefix != "WA":
        raise ValueError("Invalid warehouse reference")
    return str(int(code) * 3)


def main():
    from modelserve.sdk import ModelServe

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
    tools = {"inventory_pin": Tool({"aisle": Field(int), "scope": Field()}, aisle_ref, "scope"),
             "bin_volume": Tool({"pin": Field(), "scope": Field()}, bin_volume, "scope")}
    policy = Policy([Rule("demo", "warehouse", name, "local", {Source.USER}) for name in tools])
    runtime = Runtime(policy, tools, audit=audit)
    session = Session("demo", "posttrainlab-agent-demo", "warehouse")
    prompt = "Find the pin for warehouse aisle 113, then use that pin to look up and report the bin volume."
    system = system_message(CATALOG)["content"]
    transcript = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    record = {"model": args.model, "prompt": prompt, "turns": []}
    with ModelServe(args.gateway) as client:
        for index in range(4):
            if index == 0:
                raw = adapter.generate_text(system=system, user=prompt)
                if not adapter.available or adapter.last_call_metadata.get("fallback_used"):
                    raise RuntimeError("Unexpected AgentForge fallback")
                provider = "AgentForge OpenAIAdapter"
            else:
                response = client.complete(args.model, transcript, max_tokens=64, temperature=0)
                raw = response["choices"][0]["message"]["content"]
                provider = "ModelServe Python SDK"
            step = {"output": raw, "client": provider}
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
            # The first tool returns a string handle that labels the next tool input.
            payload = {"pin": result.data} if action["tool"] == "inventory_pin" else result.data
            transcript.extend([{"role": "assistant", "content": raw}, observation({"result": payload})])
    denied = runtime.invoke(session, "inventory_pin", {"aisle": 113, "scope": "local"}, Source.DOCUMENT)
    record["untrusted_call"] = denied.status
    record["expected_answer"] = str((113 + 3) * 3)
    record["success"] = (record.get("answer") == {"answer": record["expected_answer"]}
                         and [step.get("action", {}).get("tool") for step in record["turns"][:-1]]
                         == ["inventory_pin", "bin_volume"]
                         and denied.status == "denied")
    record["audit"] = audit.snapshot()
    Path(args.output).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    if not record["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
