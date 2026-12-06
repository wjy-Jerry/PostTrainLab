"""Local Transformers/PEFT backend for ModelServe's OpenAI-compatible route."""
import json
from threading import Lock, Thread
from time import time
from uuid import uuid4

from .inference import Generator


def create_app(model_path, model_name, adapter_path=None):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field
    from transformers import TextIteratorStreamer

    app = FastAPI(title="PostTrainLab local inference")
    model = Generator(model_path, adapter_path)
    lock = Lock()

    class Message(BaseModel):
        role: str
        content: str = Field(max_length=12000)

    class Chat(BaseModel):
        model: str
        messages: list[Message] = Field(min_length=1, max_length=24)
        max_tokens: int | None = Field(default=None, ge=1, le=256)
        max_completion_tokens: int | None = Field(default=None, ge=1, le=256)
        temperature: float | None = None
        stream: bool = False
        stream_options: dict | None = None
        response_format: dict | None = None

    @app.get("/health")
    def health():
        return {"status": "ok", "device": model.torch.cuda.get_device_name(), "model": model_name,
                "adapter": bool(adapter_path),
                "cuda_allocated_bytes": model.torch.cuda.memory_allocated(),
                "cuda_peak_allocated_bytes": model.torch.cuda.max_memory_allocated()}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def chat(request: Chat):
        if request.model != model_name:
            return JSONResponse({"error": {"message": "Unknown model"}}, status_code=404)
        if request.temperature not in (None, 0) or request.response_format:
            return JSONResponse({"error": {"message": "This backend exposes deterministic text generation"}},
                                status_code=400)
        if any(item.role not in {"system", "user", "assistant"} for item in request.messages):
            return JSONResponse({"error": {"message": "Unsupported message role"}}, status_code=400)
        messages = [[item.model_dump() for item in request.messages]]
        data = model.inputs(messages)
        prompt_count = data.input_ids.shape[1]
        if prompt_count > 2048:
            return JSONResponse({"error": {"message": "Prompt exceeds 2048 tokens"}}, status_code=400)
        completion_id = "chatcmpl-" + uuid4().hex
        created = int(time())
        budget = request.max_completion_tokens or request.max_tokens or 64

        def execute(**options):
            with lock, model.torch.inference_mode():
                ids = model.model.generate(**data, max_new_tokens=budget, do_sample=False, **options)
            output = ids[0, prompt_count:]
            eos = model.model.generation_config.eos_token_id
            stop_ids = eos if isinstance(eos, list) else [eos]
            reason = "stop" if len(output) < budget or output[-1].item() in stop_ids else "length"
            return output, reason

        def usage(output):
            return {"prompt_tokens": prompt_count, "completion_tokens": len(output),
                    "total_tokens": prompt_count + len(output)}

        def frame(kind, choices, **extra):
            return {"id": completion_id, "object": kind, "created": created, "model": model_name,
                    "choices": choices, **extra}

        if not request.stream:
            output, reason = execute()
            content = model.tokenizer.decode(output, skip_special_tokens=True)
            return frame("chat.completion", [{"index": 0, "finish_reason": reason,
                          "message": {"role": "assistant", "content": content}}], usage=usage(output))

        def stream():
            streamer = TextIteratorStreamer(model.tokenizer, skip_prompt=True, skip_special_tokens=True)
            result = {}

            def generate():
                try:
                    result["output"], result["reason"] = execute(streamer=streamer)
                except Exception as exc:
                    result["error"] = exc
                    streamer.end()

            def event(choices, **extra):
                return "data: " + json.dumps(frame("chat.completion.chunk", choices, **extra)) + "\n\n"

            worker = Thread(target=generate, daemon=True)
            worker.start()
            yield event([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
            for content in streamer:
                if content:
                    yield event([{"index": 0, "delta": {"content": content}, "finish_reason": None}])
            worker.join()
            if "error" in result:
                yield "data: " + json.dumps({"error": {"message": str(result["error"])}}) + "\n\n"
            else:
                yield event([{"index": 0, "delta": {}, "finish_reason": result["reason"]}])
                if request.stream_options and request.stream_options.get("include_usage"):
                    yield event([], usage=usage(result["output"]))
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app
