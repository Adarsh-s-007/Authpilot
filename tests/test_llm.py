"""Runs the real client against a local HTTP server, to check what goes over the wire."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from authpilot.config import Settings
from authpilot.rag.llm import (
    LLMNotConfiguredError,
    LLMOutputError,
    LLMUnavailableError,
    OpenAICompatibleModel,
    Usage,
)
from authpilot.rag.prompt import DraftCheck

ANSWER = {
    "requirement": {"status": "required", "rationale": "Listed.", "excerpts": [1]},
    "criteria": [],
}


@pytest.fixture
def server():
    state = {
        "content": json.dumps(ANSWER),
        "finish_reason": "stop",
        "requests": [],
        "status": 200,
        "headers": {},
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state["requests"].append((self.path, json.loads(body)))
            reply = json.dumps(
                {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "served-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": state["finish_reason"],
                            "message": {"role": "assistant", "content": state["content"]},
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                }
            ).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            for name, value in state["headers"].items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{http.server_port}/v1"
    yield state
    http.shutdown()


def model(server, **settings):
    return OpenAICompatibleModel(
        Settings(_env_file=None, llm_base_url=server["url"], llm_model="small", **settings)
    )


def test_request_asks_for_the_schema_and_reply_is_parsed(server):
    result = model(server).generate("system", "user", DraftCheck)
    assert result.output == DraftCheck.model_validate(ANSWER)
    [call] = result.usage.calls
    assert (result.model, result.usage) == ("served-model", Usage(12, 3, (call,)))
    assert (call.task, call.model, call.cached) == ("DraftCheck", "served-model", False)

    path, body = server["requests"][0]
    assert path == "/v1/chat/completions"
    assert body["response_format"]["json_schema"]["schema"] == DraftCheck.model_json_schema()
    assert "temperature" not in body


def test_temperature_is_sent_only_when_configured(server):
    model(server, llm_temperature=0).generate("system", "user", DraftCheck)
    assert server["requests"][0][1]["temperature"] == 0


@pytest.mark.parametrize(
    ("content", "finish_reason"),
    [(json.dumps(ANSWER), "length"), ("{}", "stop"), ("not json", "stop"), (None, "stop")],
)
def test_unusable_replies_raise(server, content, finish_reason):
    server.update(content=content, finish_reason=finish_reason)
    with pytest.raises(LLMOutputError):
        model(server).generate("system", "user", DraftCheck)


@pytest.mark.parametrize("status", [429, 500])
def test_a_server_that_is_down_busy_or_failing_is_not_a_bad_answer(server, status):
    server["status"] = status
    with pytest.raises(LLMUnavailableError, match="did not answer"):
        model(server).generate("system", "user", DraftCheck)
    nobody = Settings(_env_file=None, llm_base_url="http://127.0.0.1:9/v1", llm_model="m")
    with pytest.raises(LLMUnavailableError):
        OpenAICompatibleModel(nobody).generate("system", "user", DraftCheck)


def test_the_gateway_says_which_model_answered_and_whether_it_was_cached(server):
    server["headers"] = {"x-litellm-model-name": "openai/other-model", "x-litellm-cache-key": "k"}
    [call] = model(server).generate("system", "user", DraftCheck).usage.calls
    assert (call.model, call.cached) == ("other-model", True)


def test_usage_adds_up_and_keeps_each_call(server):
    used = model(server).generate("system", "user", DraftCheck).usage
    total = used + used
    assert (total.input_tokens, total.output_tokens, len(total.calls)) == (24, 6, 2)


def test_missing_configuration_is_explained():
    with pytest.raises(LLMNotConfiguredError, match="AUTHPILOT_LLM_BASE_URL"):
        OpenAICompatibleModel(Settings(_env_file=None))
