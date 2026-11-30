"""Call-level fallback tests for the agent chat model."""

import pytest
from langchain_core.messages import AIMessage

from config.config import AppConfig
from src.agents.metrics import record_call
from src.agents.orchestrator import _FallbackChatModel


def test_fallback_model_can_be_disabled_from_environment(monkeypatch):
    monkeypatch.setenv("REPWISE_AGENT_FALLBACK_MODEL", "")

    assert AppConfig.from_environment().agent_fallback_model is None


class StubModel:
    """A model stand-in that returns a reply or raises a configured error."""

    def __init__(self, model: str, result=None, error: Exception | None = None):
        self.model = model
        self.result = result
        self.error = error
        self.calls = 0
        self.tools = None

    def invoke(self, value, *args, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result

    def bind_tools(self, tools, **kwargs):
        self.tools = tools
        return self

    def with_structured_output(self, schema, **kwargs):
        return self


def test_falls_back_for_tool_calls_and_records_the_model_used():
    primary = StubModel("primary", error=ConnectionError("offline"))
    fallback = StubModel("fallback", result=AIMessage("ok"))
    chat_model = _FallbackChatModel(primary, fallback)

    reply = chat_model.bind_tools([{"name": "lookup"}]).invoke("question")

    assert primary.calls == 1
    assert fallback.calls == 1
    assert fallback.tools == [{"name": "lookup"}]
    assert reply.response_metadata["repwise_model"] == "fallback"
    assert record_call("test", 0.0, reply).model == "fallback"


def test_structured_calls_use_primary_without_invoking_fallback():
    primary = StubModel("primary", result=AIMessage("ok"))
    fallback = StubModel("fallback", result=AIMessage("backup"))
    chat_model = _FallbackChatModel(primary, fallback)

    reply = chat_model.with_structured_output(dict, include_raw=True).invoke("prompt")

    assert reply.response_metadata["repwise_model"] == "primary"
    assert primary.calls == 1
    assert fallback.calls == 0


def test_surfaces_fallback_error_when_both_models_fail():
    primary = StubModel("primary", error=ConnectionError("primary offline"))
    fallback = StubModel("fallback", error=RuntimeError("fallback unavailable"))
    chat_model = _FallbackChatModel(primary, fallback)

    with pytest.raises(RuntimeError, match="fallback unavailable") as raised:
        chat_model.invoke("question")

    assert isinstance(raised.value.__cause__, ConnectionError)
