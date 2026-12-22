"""Chat model access through any OpenAI-compatible endpoint.

The LiteLLM gateway planned for a later phase speaks the same protocol, so adding it only changes
the base URL.
"""

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from authpilot.config import Settings

T = TypeVar("T", bound=BaseModel)


class LLMNotConfiguredError(RuntimeError):
    pass


class LLMOutputError(RuntimeError):
    """The model stopped early, refused, or returned output that does not fit the schema."""


@dataclass
class LLMResult(Generic[T]):
    output: T
    model: str
    input_tokens: int
    output_tokens: int


class ChatModel(Protocol):
    def generate(self, system: str, user: str, schema: type[T]) -> LLMResult[T]: ...


class OpenAICompatibleModel:
    def __init__(self, settings: Settings):
        if not settings.llm_base_url or not settings.llm_model:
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
        response = self._client.chat.completions.create(
            model=self._settings.llm_model,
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
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise LLMOutputError(f"model stopped with finish_reason={choice.finish_reason!r}")
        try:
            output = schema.model_validate_json(choice.message.content)
        except ValidationError as error:
            raise LLMOutputError(f"output does not match {schema.__name__}: {error}") from error
        usage = response.usage
        return LLMResult(
            output=output,
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )
