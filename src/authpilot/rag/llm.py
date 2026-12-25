"""Chat model access through any OpenAI-compatible endpoint: the gateway or a model server."""

import time
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from authpilot.config import Settings
from authpilot.schemas import ModelCall

T = TypeVar("T", bound=BaseModel)


class LLMNotConfiguredError(RuntimeError):
    pass


class LLMUnavailableError(RuntimeError):
    """The model server cannot be reached, is overloaded, or takes too long."""


class LLMOutputError(RuntimeError):
    """The model stopped early, refused, or returned output that does not fit the schema."""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: tuple[ModelCall, ...] = ()

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.calls + other.calls,
        )


@dataclass
class LLMResult(Generic[T]):
    output: T
    model: str
    usage: Usage = Usage()


class ChatModel(Protocol):
    def generate(self, system: str, user: str, schema: type[T]) -> LLMResult[T]: ...


class OpenAICompatibleModel:
    def __init__(self, settings: Settings, name: str | None = None):
        """`name` replaces the configured model."""
        self._name = name or settings.llm_model
        if not settings.llm_base_url or not self._name:
            raise LLMNotConfiguredError(
                "Set AUTHPILOT_LLM_BASE_URL and AUTHPILOT_LLM_MODEL to an OpenAI-compatible "
                "endpoint. See .env.example."
            )
        self._settings = settings
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            # Local servers ignore the key, but the client requires one.
            api_key=settings.llm_api_key or "not-needed",
            timeout=settings.llm_timeout_s,
        )

    def generate(self, system: str, user: str, schema: type[T]) -> LLMResult[T]:
        # Sent only when set: some current hosted models reject sampling parameters.
        temperature = self._settings.llm_temperature
        extra = {} if temperature is None else {"temperature": temperature}
        started = time.perf_counter()
        try:
            reply = self._create(system, user, schema, extra)
        # A timeout is an APIConnectionError. The gateway's own limits give a RateLimitError.
        except (APIConnectionError, InternalServerError, RateLimitError) as error:
            raise LLMUnavailableError(
                f"The model at {self._settings.llm_base_url} did not answer: {error}"
            ) from error
        seconds = round(time.perf_counter() - started, 3)
        response = reply.parse()
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise LLMOutputError(f"model stopped with finish_reason={choice.finish_reason!r}")
        try:
            output = schema.model_validate_json(choice.message.content)
        except ValidationError as error:
            raise LLMOutputError(f"output does not match {schema.__name__}: {error}") from error
        usage = response.usage
        tokens = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
        # The gateway says in its headers which model answered, and if the answer was in its cache.
        model = reply.headers.get("x-litellm-model-name", response.model).removeprefix("openai/")
        call = ModelCall(
            task=schema.__name__,
            model=model,
            input_tokens=tokens[0],
            output_tokens=tokens[1],
            seconds=seconds,
            cached="x-litellm-cache-key" in reply.headers,
        )
        return LLMResult(output=output, model=model, usage=Usage(*tokens, (call,)))

    def _create(self, system: str, user: str, schema: type[BaseModel], extra: dict):
        return self._client.chat.completions.with_raw_response.create(
            model=self._name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=self._settings.llm_max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                    "strict": True,
                },
            },
            **extra,
        )
