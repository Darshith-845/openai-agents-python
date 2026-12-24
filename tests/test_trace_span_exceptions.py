from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    InputGuardrailTripwireTriggered,
    MaxTurnsExceeded,
    OutputGuardrail,
    OutputGuardrailTripwireTriggered,
    RunConfig,
    Runner,
    custom_span,
    function_tool,
    get_current_trace,
    trace,
)
from agents.exceptions import _mark_error_data_redacted
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.tracing import Span, Trace, setup as tracing_setup
from agents.tracing.provider import DefaultTraceProvider

from .testing_processor import SpanProcessorForTests

MODES = ["run", "run_sync", "run_streamed"]


class ExceptionRecorder(SpanProcessorForTests):
    """Records exception types the way an OpenTelemetry bridge would set error.type."""

    def __init__(self) -> None:
        super().__init__()
        self.span_exceptions: list[tuple[str, type[BaseException]]] = []
        self.trace_exceptions: list[tuple[str, type[BaseException]]] = []
        self.reported_span_ids: list[str] = []
        self.trace_ids: list[str] = []
        self.order: list[str] = []

    def on_span_exception(self, span: Span[Any], exception_type: type[BaseException]) -> None:
        assert span.ended_at is None
        assert isinstance(exception_type, type) and issubclass(exception_type, BaseException)
        self.span_exceptions.append((span.span_data.type, exception_type))
        self.reported_span_ids.append(span.span_id)
        self.order.append(f"span_exception:{span.span_data.type}")

    def on_span_end(self, span: Span[Any]) -> None:
        super().on_span_end(span)
        self.order.append(f"span_end:{span.span_data.type}")

    def on_trace_exception(self, trace: Trace, exception_type: type[BaseException]) -> None:
        assert isinstance(exception_type, type) and issubclass(exception_type, BaseException)
        self.trace_exceptions.append((trace.name, exception_type))
        self.order.append("trace_exception")

    def on_trace_end(self, trace: Trace) -> None:
        super().on_trace_end(trace)
        self.trace_ids.append(trace.trace_id)
        self.order.append("trace_end")

    def span_types_with(self, exception_type: type[BaseException]) -> set[str]:
        return {kind for kind, reported in self.span_exceptions if reported is exception_type}


class FailingRecorder(SpanProcessorForTests):
    def on_span_exception(self, span: Span[Any], exception_type: type[BaseException]) -> None:
        raise RuntimeError("processor broke")

    def on_trace_exception(self, trace: Trace, exception_type: type[BaseException]) -> None:
        raise RuntimeError("processor broke")


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> ExceptionRecorder:
    recorder = ExceptionRecorder()
    provider = DefaultTraceProvider()
    # The failing processor comes first: it must not stop the others or change the error.
    provider.set_processors([FailingRecorder(), recorder, SpanProcessorForTests()])
    monkeypatch.setattr(tracing_setup, "GLOBAL_TRACE_PROVIDER", provider)
    return recorder


def _run(mode: str, agent: Agent[Any], **kwargs: Any) -> Any:
    if mode == "run_sync":
        return Runner.run_sync(agent, "hi", **kwargs)

    async def go() -> Any:
        if mode == "run_streamed":
            result = Runner.run_streamed(agent, "hi", **kwargs)
            async for _ in result.stream_events():
                pass
            return result
        return await Runner.run(agent, "hi", **kwargs)

    return asyncio.run(go())


@pytest.mark.parametrize("mode", MODES)
def test_model_error_reaches_trace_and_runner_spans(recorder: ExceptionRecorder, mode: str) -> None:
    error = RuntimeError("model is down")
    agent = Agent(name="failing", model=ScriptedModel([ModelStep(error=error)]))

    with pytest.raises(RuntimeError) as raised:
        _run(mode, agent)

    assert raised.value is error
    assert recorder.trace_exceptions == [("Agent workflow", RuntimeError)]
    assert {"agent", "task", "turn"} <= recorder.span_types_with(RuntimeError)
    # Each span reports once, and the type always comes right before its end.
    assert len(recorder.reported_span_ids) == len(set(recorder.reported_span_ids))
    for index, event in enumerate(recorder.order):
        if event.startswith("span_exception:"):
            assert recorder.order[index + 1] == "span_end:" + event.split(":", 1)[1]
        if event == "trace_exception":
            assert recorder.order[index + 1] == "trace_end"


@pytest.mark.parametrize("mode", MODES)
def test_max_turns_reports_the_error_the_caller_receives(
    recorder: ExceptionRecorder, mode: str
) -> None:
    @function_tool
    def ping() -> str:
        return "pong"

    agent = Agent(
        name="looping",
        tools=[ping],
        model=ScriptedModel(
            [
                [function_call("ping", "{}", call_id="c1")],
                [function_call("ping", "{}", call_id="c2")],
            ]
        ),
    )

    with pytest.raises(MaxTurnsExceeded) as raised:
        _run(mode, agent, max_turns=1)

    assert recorder.trace_exceptions == [("Agent workflow", MaxTurnsExceeded)]
    assert type(raised.value) is MaxTurnsExceeded
    assert "agent" in recorder.span_types_with(MaxTurnsExceeded)


@pytest.mark.parametrize("mode", MODES)
def test_successful_run_reports_nothing(recorder: ExceptionRecorder, mode: str) -> None:
    agent = Agent(name="ok", model=ScriptedModel([[assistant_message("done")]]))

    _run(mode, agent)

    assert recorder.span_exceptions == []
    assert recorder.trace_exceptions == []


@pytest.mark.parametrize("mode", MODES)
def test_tool_error_handled_by_the_sdk_reports_nothing(
    recorder: ExceptionRecorder, mode: str
) -> None:
    @function_tool
    def broken() -> str:
        raise ValueError("tool failed")

    agent = Agent(
        name="tools",
        tools=[broken],
        model=ScriptedModel(
            [[function_call("broken", "{}", call_id="c1")], [assistant_message("done")]]
        ),
    )

    _run(mode, agent)

    # The tool error became tool output, so it lives on span.error, not here.
    assert recorder.span_exceptions == []
    assert recorder.trace_exceptions == []
    function_spans = [s for s in recorder.get_ordered_spans() if s.span_data.type == "function"]
    assert function_spans and function_spans[0].error is not None


@pytest.mark.parametrize("mode", MODES)
def test_tracing_disabled_reports_nothing(recorder: ExceptionRecorder, mode: str) -> None:
    agent = Agent(name="failing", model=ScriptedModel([ModelStep(error=RuntimeError("x"))]))

    with pytest.raises(RuntimeError):
        _run(mode, agent, run_config=RunConfig(tracing_disabled=True))

    assert recorder.span_exceptions == []
    assert recorder.trace_exceptions == []


def _blocking_agent(started: asyncio.Event) -> Agent[Any]:
    async def wait_forever(_call: Any) -> ModelStep:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    return Agent(name="slow", model=ScriptedModel([ModelStep.respond(wait_forever)]))


def _cancelled_span_types(recorder: ExceptionRecorder) -> set[str]:
    return {
        kind
        for kind, reported in recorder.span_exceptions
        if issubclass(reported, asyncio.CancelledError)
    }


@pytest.mark.asyncio
async def test_cancelled_run_reports_cancelled_error(recorder: ExceptionRecorder) -> None:
    started = asyncio.Event()
    task = asyncio.create_task(Runner.run(_blocking_agent(started), "hi"))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(recorder.trace_exceptions) == 1
    assert issubclass(recorder.trace_exceptions[0][1], asyncio.CancelledError)
    cancelled_types = {
        kind
        for kind, reported in recorder.span_exceptions
        if issubclass(reported, asyncio.CancelledError)
    }
    assert {"agent", "task", "turn"} <= cancelled_types


@pytest.mark.asyncio
async def test_cancelled_stream_reports_cancelled_error(recorder: ExceptionRecorder) -> None:
    started = asyncio.Event()
    result = Runner.run_streamed(_blocking_agent(started), "hi")

    async def consume() -> None:
        async for _ in result.stream_events():
            pass

    consumer = asyncio.create_task(consume())
    await started.wait()
    result.cancel()
    await consumer

    assert len(recorder.trace_exceptions) == 1
    assert issubclass(recorder.trace_exceptions[0][1], asyncio.CancelledError)
    assert "agent" in {
        kind
        for kind, reported in recorder.span_exceptions
        if issubclass(reported, asyncio.CancelledError)
    }


class StopRequested(BaseException):
    """A BaseException that is not an Exception, like KeyboardInterrupt."""


def test_manual_trace_and_span_report_base_exceptions(recorder: ExceptionRecorder) -> None:
    error = StopRequested()

    with pytest.raises(StopRequested):
        with trace("manual"):
            with custom_span("work"):
                raise error

    assert recorder.span_exceptions == [("custom", StopRequested)]
    assert recorder.trace_exceptions == [("manual", StopRequested)]


def test_caller_trace_reports_the_run_error_once(recorder: ExceptionRecorder) -> None:
    error = RuntimeError("model is down")
    agent = Agent(name="failing", model=ScriptedModel([ModelStep(error=error)]))

    async def go() -> None:
        with trace("outer"):
            await Runner.run(agent, "hi")

    with pytest.raises(RuntimeError):
        asyncio.run(go())

    assert recorder.trace_exceptions == [("outer", RuntimeError)]


def test_generator_exit_and_finished_spans_are_skipped(recorder: ExceptionRecorder) -> None:
    def gen():
        with custom_span("generator"):
            yield 1

    iterator = gen()
    next(iterator)
    iterator.close()

    with pytest.raises(ValueError):
        with custom_span("finished early") as span:
            span.finish()
            raise ValueError("after finish")

    assert recorder.span_exceptions == []


def test_data_redacted_errors_report_their_type(recorder: ExceptionRecorder) -> None:
    error = ValueError("secret")
    _mark_error_data_redacted(error)

    with pytest.raises(ValueError):
        with trace("redacted"):
            with custom_span("work"):
                raise error

    assert recorder.span_exceptions == [("custom", ValueError)]
    assert recorder.trace_exceptions == [("redacted", ValueError)]


def test_processors_that_do_not_opt_in_are_not_called(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class Plain(SpanProcessorForTests):
        def __getattribute__(self, name: str) -> Any:
            if name in ("on_span_exception", "on_trace_exception"):
                calls.append(name)
            return super().__getattribute__(name)

    provider = DefaultTraceProvider()
    provider.set_processors([Plain()])
    monkeypatch.setattr(tracing_setup, "GLOBAL_TRACE_PROVIDER", provider)

    with pytest.raises(ValueError):
        with trace("plain"):
            with custom_span("work"):
                raise ValueError("x")

    assert calls == []


def test_exception_is_not_exported(recorder: ExceptionRecorder) -> None:
    with pytest.raises(ValueError):
        with trace("export"):
            with custom_span("work"):
                raise ValueError("secret detail")

    exported = [span.export() for span in recorder.get_ordered_spans()]
    assert "secret detail" not in repr(exported)
    assert all(item is None or item["error"] is None for item in exported)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["input", "output"])
def test_guardrail_tripwire_reports_the_error_the_caller_receives(
    recorder: ExceptionRecorder, mode: str, kind: str
) -> None:
    def trip(_ctx: Any, _agent: Any, _value: Any) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    guardrails: dict[str, Any] = (
        {"input_guardrails": [InputGuardrail(guardrail_function=trip)]}
        if kind == "input"
        else {"output_guardrails": [OutputGuardrail(guardrail_function=trip)]}
    )
    agent = Agent(name="guarded", model=ScriptedModel([[assistant_message("done")]]), **guardrails)

    with pytest.raises(
        (InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered)
    ) as raised:
        _run(mode, agent)

    assert recorder.trace_exceptions == [("Agent workflow", type(raised.value))]
    assert "agent" in recorder.span_types_with(type(raised.value))


class PickySubclassError(RuntimeError):
    """A subclass, so processors can tell it apart from its base by type alone."""

    def __str__(self) -> str:
        raise AssertionError("tracing must not read the exception's message")


def test_only_the_exact_type_is_passed(recorder: ExceptionRecorder) -> None:
    with pytest.raises(PickySubclassError):
        with trace("typed"):
            with custom_span("work"):
                raise PickySubclassError("secret detail")

    assert recorder.span_exceptions == [("custom", PickySubclassError)]
    assert recorder.trace_exceptions == [("typed", PickySubclassError)]


class CancelledExportRecorder(SpanProcessorForTests):
    """A processor whose export was cancelled, as in #6993's counting-callback test."""

    def _cancelled_export(self) -> None:
        export: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        export.cancel()
        export.result()

    def on_span_exception(self, span: Span[Any], exception_type: type[BaseException]) -> None:
        self._cancelled_export()

    def on_trace_exception(self, trace: Trace, exception_type: type[BaseException]) -> None:
        self._cancelled_export()


@pytest.fixture
def cancelled_export(monkeypatch: pytest.MonkeyPatch) -> ExceptionRecorder:
    recorder = ExceptionRecorder()
    provider = DefaultTraceProvider()
    # The cancelled export comes first: the processors after it must still be called.
    provider.set_processors([CancelledExportRecorder(), recorder])
    monkeypatch.setattr(tracing_setup, "GLOBAL_TRACE_PROVIDER", provider)
    return recorder


@pytest.mark.parametrize("mode", MODES)
def test_cancelled_export_in_a_callback_keeps_the_run_error(
    cancelled_export: ExceptionRecorder, mode: str
) -> None:
    error = RuntimeError("model is down")

    async def run_once(agent: Agent[Any]) -> None:
        if mode == "run_streamed":
            result = Runner.run_streamed(agent, "hi")
            async for _ in result.stream_events():
                pass
        else:
            await Runner.run(agent, "hi")

    async def go() -> list[str]:
        trace_ids: list[str] = []
        for _ in range(2):
            agent = Agent(name="failing", model=ScriptedModel([ModelStep(error=error)]))
            with pytest.raises(RuntimeError) as raised:
                await run_once(agent)
            assert raised.value is error
            # The failed run's trace must not stay current for the next run in this task.
            assert get_current_trace() is None
            trace_ids.append(cancelled_export.trace_ids[-1])
        return trace_ids

    if mode == "run_sync":
        for _ in range(2):
            agent = Agent(name="failing", model=ScriptedModel([ModelStep(error=error)]))
            with pytest.raises(RuntimeError) as raised:
                Runner.run_sync(agent, "hi")
            assert raised.value is error
            assert get_current_trace() is None
        trace_ids = cancelled_export.trace_ids
    else:
        trace_ids = asyncio.run(go())

    assert len(set(trace_ids)) == 2
    assert cancelled_export.trace_exceptions == [
        ("Agent workflow", RuntimeError),
        ("Agent workflow", RuntimeError),
    ]
    assert {"agent", "task", "turn"} <= cancelled_export.span_types_with(RuntimeError)


@pytest.mark.asyncio
async def test_cancelled_export_does_not_hide_a_real_cancellation(
    cancelled_export: ExceptionRecorder,
) -> None:
    started = asyncio.Event()
    task = asyncio.create_task(Runner.run(_blocking_agent(started), "hi"))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert task.cancelled()
    assert len(cancelled_export.trace_exceptions) == 1
    assert issubclass(cancelled_export.trace_exceptions[0][1], asyncio.CancelledError)


@pytest.mark.asyncio
async def test_cancelled_export_does_not_hide_a_cancelled_stream(
    cancelled_export: ExceptionRecorder,
) -> None:
    started = asyncio.Event()
    result = Runner.run_streamed(_blocking_agent(started), "hi")

    async def consume() -> None:
        async for _ in result.stream_events():
            pass

    consumer = asyncio.create_task(consume())
    await started.wait()
    result.cancel()
    await consumer

    assert result.is_complete
    assert len(cancelled_export.trace_exceptions) == 1
    assert issubclass(cancelled_export.trace_exceptions[0][1], asyncio.CancelledError)
