"""Retries with backoff, the fallback model and the cost per task (course S10).

The primary model is broken on purpose: no Ollama is needed.
"""

from __future__ import annotations

import httpx
import pytest
from langchain_core.messages import AIMessage

from config.config import AppConfig
from src.agents.metrics import ModelCall, Recorder, record_call, task_cost
from src.llm.ollama import OllamaGenerator
from src.llm.resilience import (
    ResilientChatModel,
    call_with_retry,
    is_transient,
    should_fall_back,
    with_fallback,
)


class ResponseError(Exception):
    """Stands in for ``ollama.ResponseError`` (matched by class name)."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.error = message
        self.status_code = status_code


class Flaky:
    """Fails with the given errors, then answers."""

    def __init__(self, *errors, answer="ok"):
        self.errors = list(errors)
        self.answer = answer
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.answer


def test_transient_errors_are_the_ones_worth_retrying():
    assert is_transient(ConnectionError("refused"))
    assert is_transient(httpx.ConnectError("refused"))
    assert is_transient(ResponseError("busy", 503)) and is_transient(
        ResponseError("slow down", 429)
    )
    assert not is_transient(
        httpx.ReadTimeout("slow")
    )  # the time budget is already spent
    assert not is_transient(ResponseError("model 'x' not found", 404))
    assert not is_transient(ValueError("bad JSON"))


def test_provider_failures_fall_back_but_bad_answers_do_not():
    assert should_fall_back(ConnectionError("refused"))
    assert should_fall_back(httpx.ReadTimeout("slow"))
    assert should_fall_back(ResponseError("model 'qwen' not found", 404))
    assert not should_fall_back(ValueError("unreadable plan"))


def test_retry_waits_with_exponential_backoff_and_jitter():
    waits = []
    call = Flaky(ConnectionError("down"), ResponseError("busy", 503))

    assert (
        call_with_retry(call, attempts=3, sleep=waits.append, jitter=lambda: 0.5)
        == "ok"
    )
    assert call.calls == 3
    assert waits == [0.5, 1.0]  # base 0.5 s, doubled, times (0.5 + 0.5)


def test_retry_gives_up_on_a_permanent_error_or_after_the_last_attempt():
    waits = []
    permanent = Flaky(ResponseError("model not found", 404))
    with pytest.raises(ResponseError):
        call_with_retry(permanent, attempts=3, sleep=waits.append)
    assert permanent.calls == 1 and waits == []

    down = Flaky(*(ConnectionError("down") for _ in range(5)))
    with pytest.raises(ConnectionError):
        call_with_retry(down, attempts=3, sleep=waits.append, jitter=lambda: 0.0)
    assert down.calls == 3


def test_the_fallback_answers_when_the_primary_is_broken():
    broken = Flaky(*(ConnectionError("down") for _ in range(3)))
    result, used = with_fallback(
        broken, lambda: "from fallback", attempts=3, sleep=lambda s: None
    )
    assert (result, used) == ("from fallback", True)
    assert broken.calls == 3

    assert with_fallback(lambda: "primary", lambda: "fallback")[0] == "primary"
    # No fallback configured, or a bad answer: the primary's error comes back.
    with pytest.raises(ConnectionError):
        with_fallback(Flaky(ConnectionError("down")), None, attempts=1)
    with pytest.raises(ValueError):
        with_fallback(Flaky(ValueError("bad JSON")), lambda: "fallback", attempts=1)


class FakeChat:
    """A chat model that fails or answers, and records what was bound."""

    def __init__(self, name, error=None):
        self.model = name
        self.error = error
        self.bound = None

    def bind_tools(self, tools, **kwargs):
        self.bound = tools
        return self

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages, config=None, **kwargs):
        if self.error:
            raise self.error
        return AIMessage(
            content=f"answer from {self.model}",
            response_metadata={"model": self.model},
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 100,
                "total_tokens": 1100,
            },
        )


def test_the_agent_model_wrapper_falls_back_for_tools_structured_output_and_answers():
    primary = FakeChat(
        "qwen3.5:4b", error=ResponseError("model 'qwen3.5:4b' not found", 404)
    )
    fallback = FakeChat("llama3.1")
    llm = ResilientChatModel(primary, fallback, attempts=2, sleep=lambda s: None)

    assert llm.bind_tools(["search"]).invoke([]).content == "answer from llama3.1"
    assert fallback.bound == ["search"]
    assert llm.with_structured_output(dict).invoke([]).content == "answer from llama3.1"
    reply = llm.invoke([])
    assert reply.content == "answer from llama3.1"
    # The metrics see which model answered.
    assert record_call("final answer", 0.0, reply).model == "llama3.1"

    alone = ResilientChatModel(
        FakeChat("qwen3.5:4b", error=ConnectionError("down")), None, attempts=1
    )
    with pytest.raises(ConnectionError):
        alone.invoke([])


def test_metrics_count_fallback_calls_and_estimate_the_cost():
    recorder = Recorder(
        "qwen3.5:4b",
        fallback_model="llama3.1",
        price_input_per_mtok=0.15,
        price_output_per_mtok=0.60,
    )
    recorder.model_calls = [
        ModelCall(
            purpose="plan",
            seconds=1,
            input_tokens=5000,
            output_tokens=400,
            model="qwen3.5:4b",
        ),
        ModelCall(
            purpose="answer",
            seconds=1,
            input_tokens=4000,
            output_tokens=400,
            model="llama3.1:latest",
        ),
    ]
    metrics = recorder.build("qwen3.5:4b", 10.0, [])

    assert metrics.fallback_calls == 1
    # Course S10 example: 9 000 input + 800 output tokens ≈ 0.0018 $.
    assert metrics.cost_usd == pytest.approx(0.00183)
    assert task_cost(9000, 800, 0.15, 0.60) == pytest.approx(0.00183)
    assert (metrics.price_input_per_mtok, metrics.price_output_per_mtok) == (0.15, 0.60)


def test_plan_generation_uses_the_fallback_model(monkeypatch):
    asked = []

    class Client:
        def __init__(self, host, timeout):
            self.host = host

        def chat(self, model, **kwargs):
            asked.append((model, self.host))
            if model == "qwen3.5:4b":
                raise ConnectionError("Ollama is down")
            return {
                "message": {"content": "{}"},
                "prompt_eval_count": 10,
                "eval_count": 5,
            }

    import ollama

    monkeypatch.setattr(ollama, "Client", Client)
    monkeypatch.setattr("src.llm.resilience.time.sleep", lambda s: None)
    generator = OllamaGenerator(
        "qwen3.5:4b",
        "http://primary:11434",
        fallback_model="llama3.1",
        fallback_url="http://backup:11434",
        retries=1,
    )

    content, prompt_tokens, output_tokens = generator._generate_content(
        "system", "user", {}
    )

    assert content == "{}" and (prompt_tokens, output_tokens) == (10, 5)
    assert asked == [
        ("qwen3.5:4b", "http://primary:11434"),
        ("qwen3.5:4b", "http://primary:11434"),
        ("llama3.1", "http://backup:11434"),
    ]
    assert generator.last_model == "llama3.1"


def test_fallback_settings_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("REPWISE_FALLBACK_MODEL", "llama3.1")
    monkeypatch.setenv("REPWISE_MODEL_RETRIES", "0")
    monkeypatch.setenv("REPWISE_PRICE_INPUT_PER_MTOK", "2.5")
    monkeypatch.setenv("REPWISE_PRICE_OUTPUT_PER_MTOK", "10")
    config = AppConfig.from_environment()

    assert (config.fallback_model, config.model_retries) == ("llama3.1", 0)
    assert (config.price_input_per_mtok, config.price_output_per_mtok) == (2.5, 10.0)
    monkeypatch.setenv("REPWISE_PRICE_INPUT_PER_MTOK", "-1")
    with pytest.raises(ValueError):
        AppConfig.from_environment()


def test_the_agent_model_has_a_fallback_only_when_configured():
    from src.agents.orchestrator import build_chat_model

    llm = build_chat_model(
        AppConfig(agent_model="qwen3.5:4b", fallback_model="llama3.1", model_retries=1)
    )
    assert (llm.model, llm.fallback_model, llm.attempts) == (
        "qwen3.5:4b",
        "llama3.1",
        2,
    )
    assert build_chat_model(AppConfig(agent_model="qwen3.5:4b")).fallback is None
    assert (
        build_chat_model(
            AppConfig(agent_model="qwen3.5:4b", fallback_model="qwen3.5:4b")
        ).fallback
        is None
    )
