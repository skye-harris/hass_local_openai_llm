"""Tests for LocalAiEntity._run_agent_loop."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator
from copy import deepcopy
from types import MappingProxyType
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import asyncio
import openai
import pytest
import voluptuous as vol
from custom_components.local_openai.const import CONF_TEMPERATURE
from custom_components.local_openai.conversation import LocalAiConversationEntity
from custom_components.local_openai.entity import (
    MAX_TOOL_ITERATIONS,
    AgentContext,
    _format_structured_output,
    resolve_parallel_tool_calls,
)
from homeassistant.components import conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.completion_usage import (
    CompletionTokensDetails,
    CompletionUsage,
    PromptTokensDetails,
)


class MockContent(conversation.AssistantContent):
    """Minimal Content for async_add_delta_content_stream."""

    def __init__(
        self,
        content: str = "hello",
        thinking_content: str | None = None,
        tool_calls: list | None = None,
    ) -> None:
        super().__init__(
            agent_id="test_agent",
            content=content,
            thinking_content=thinking_content,
            tool_calls=tool_calls,
        )


class TestRunAgentLoopSingleIteration:
    """Test _run_agent_loop with a single successful iteration."""

    async def test_single_iteration_no_tools(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test loop completes in one iteration when no tool results."""
        entity = mock_conversation_entity

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(index=0, delta=ChoiceDelta(content="hi", role="assistant"))
            ],
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test", "messages": []}

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        entity.entry.runtime_data.chat.completions.create.assert_called_once()
        assert len(model_args["messages"]) == 1

    async def test_tool_call_iteration(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test loop continues when there are unresponded tool results."""
        entity = mock_conversation_entity

        tool_call = ChoiceDeltaToolCall(
            index=0,
            id="call_1",
            type="function",
            function=ChoiceDeltaToolCallFunction(
                name="test_fn",
                arguments='{"arg": "val"}',
            ),
        )
        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[tool_call],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        )

        call_count = 0

        def create_side_effect(**kwargs) -> MagicMock:
            nonlocal call_count
            call_count += 1
            mock_stream = MagicMock()

            async def async_gen():
                yield chunk

            mock_stream.__aiter__ = MagicMock(return_value=async_gen())
            return mock_stream

        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            side_effect=create_side_effect
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.content = []

        def get_unresponded():
            return chat_log.content and chat_log.content[-1].role == "tool_result"

        chat_log.unresponded_tool_results = property(get_unresponded)

        model_args = {"model": "test", "messages": []}

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        assert call_count == MAX_TOOL_ITERATIONS
        assert len(model_args["messages"]) == MAX_TOOL_ITERATIONS


class TestRunAgentLoopExtraBody:
    """Test extra_body construction within the agent loop."""

    async def test_extra_body_rebuilt_each_iteration(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test extra_body is rebuilt per iteration and keeps the conversation ID."""
        entity = mock_conversation_entity

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(index=0, delta=ChoiceDelta(content="hi", role="assistant"))
            ],
        )

        def create_side_effect(**kwargs) -> MagicMock:
            # A fresh stream per request: every iteration generates "hi".
            mock_stream = MagicMock()

            async def async_gen():
                yield chunk

            mock_stream.__aiter__ = MagicMock(return_value=async_gen())
            return mock_stream

        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            side_effect=create_side_effect
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.content = []
        chat_log.unresponded_tool_results = property(lambda _self: True)

        contexts: list[AgentContext] = []

        def fake_extra_body(context: AgentContext) -> None:
            contexts.append(context)
            context.extra_body["metadata"] = {
                "session_id": context.conversation_id,
            }
            if context.iteration == 0:
                context.extra_body["first_only"] = True

        entity._get_extra_body_args = fake_extra_body

        model_args = {"model": "test", "messages": []}

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(conversation_id="conv-1"),
        )

        assert len(contexts) == MAX_TOOL_ITERATIONS
        assert all(context.conversation_id == "conv-1" for context in contexts)
        # Same context object is reused and mutated each iteration
        assert all(context is contexts[0] for context in contexts)
        assert contexts[0].iteration == MAX_TOOL_ITERATIONS - 1
        # first_only persists because the same context is reused
        assert model_args["extra_body"] == {
            "metadata": {"session_id": "conv-1"},
            "first_only": True,
        }


class TestRunAgentLoopErrorHandling:
    """Test _run_agent_loop error handling."""

    async def test_openai_error_raises_homeassistant_error(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test OpenAIError is wrapped in HomeAssistantError."""
        entity = mock_conversation_entity

        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            side_effect=openai.APIConnectionError(request=MagicMock())
        )

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.unresponded_tool_results = []

        model_args = {"model": "test", "messages": []}

        with pytest.raises(
            HomeAssistantError,
            match="API server returned an error. Check the system logs for further details.",
        ):
            await entity._run_agent_loop(
                entity.entry.runtime_data,
                model_args,
                chat_log,
                context=AgentContext(),
            )

    async def test_stream_error_raises_homeassistant_error(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test streaming error is wrapped in HomeAssistantError."""
        entity = mock_conversation_entity

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(index=0, delta=ChoiceDelta(content="hi", role="assistant"))
            ],
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content_fail(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            raise RuntimeError("stream broken")
            yield  # pragma: no cover

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content_fail
        chat_log.unresponded_tool_results = []

        model_args = {"model": "test", "messages": []}

        with pytest.raises(
            HomeAssistantError,
            match="Error handling API response. Check the system logs for further details.",
        ):
            await entity._run_agent_loop(
                entity.entry.runtime_data,
                model_args,
                chat_log,
                context=AgentContext(),
            )

    async def test_tool_args_decode_failure_injects_error_result(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test malformed tool call arguments injects error result and continues loop."""
        entity = mock_conversation_entity

        tool_call = ChoiceDeltaToolCall(
            index=0,
            id="call_1",
            type="function",
            function=ChoiceDeltaToolCallFunction(
                name="test_fn",
                arguments='{"arg": broken-json',
            ),
        )
        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[tool_call],
                    ),
                )
            ],
            usage=None,
        )

        # Add finish_reason to trigger the tool call parsing
        chunk_with_finish = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(),
                    finish_reason="tool_calls",
                )
            ],
            usage=None,
        )

        mock_stream = MagicMock()

        async def async_gen():
            for item in [chunk, chunk_with_finish]:
                yield item

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[
            conversation.AssistantContent | conversation.ToolResultContent, None
        ]:
            # Read the model stream like the real ChatLog does
            async for _ in stream_gen:
                pass
            assistant = MockContent(
                content="",
                tool_calls=[
                    llm.ToolInput(
                        id="call_1",
                        tool_name="test_fn",
                        tool_args={"json_decode_failure": '{"arg": broken-json'},
                        external=True,
                    )
                ],
            )
            yield assistant
            chat_log.content.append(assistant)
            error_content = conversation.ToolResultContent(
                agent_id="test_agent",
                tool_call_id="call_1",
                tool_name="test_fn",
                result=llm.ToolResult(
                    data={
                        "error": 'Failed to parse tool arguments: {"arg": broken-json\n\nCheck your JSON and try again.',
                    }
                ),
            )
            yield error_content
            chat_log.content.append(error_content)

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.content = []

        def get_unresponded():
            return chat_log.content and chat_log.content[-1].role == "tool_result"

        chat_log.unresponded_tool_results = property(get_unresponded)

        call_count = 0

        def create_side_effect(**kwargs) -> MagicMock:
            nonlocal call_count
            call_count += 1
            mock_stream = MagicMock()
            mock_stream.__aiter__ = MagicMock(return_value=async_gen())
            return mock_stream

        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            side_effect=create_side_effect
        )

        model_args = {"model": "test", "messages": []}

        # Should not raise - error is injected and loop continues
        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        # Verify the loop ran all iterations (tool error keeps it going)
        assert call_count == MAX_TOOL_ITERATIONS
        # Verify tool error result was injected into chat log in each iteration
        assert len(chat_log.content) == MAX_TOOL_ITERATIONS * 2
        for i in range(0, len(chat_log.content), 2):
            assistant_content = chat_log.content[i]
            assert isinstance(assistant_content, conversation.AssistantContent)
            assert assistant_content.tool_calls is not None
            assert len(assistant_content.tool_calls) == 1
            assert assistant_content.tool_calls[0].external is True
            error_content = chat_log.content[i + 1]
            assert isinstance(error_content, conversation.ToolResultContent)
            assert error_content.tool_name == "test_fn"
            assert error_content.tool_call_id == "call_1"
            assert (
                "Failed to parse tool arguments" in error_content.result.data["error"]
            )

    async def test_stop_directive_injected_on_final_iteration(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test stop directive is injected and tool_choice set to none on the final iteration."""
        entity = mock_conversation_entity

        tool_call = ChoiceDeltaToolCall(
            index=0,
            id="call_1",
            type="function",
            function=ChoiceDeltaToolCallFunction(
                name="test_fn",
                arguments='{"arg": "val"}',
            ),
        )
        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[tool_call],
                    ),
                )
            ],
        )

        chunk_with_finish = ChatCompletionChunk(
            id="test",
            created=0,
            model="test",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(),
                    finish_reason="tool_calls",
                )
            ],
            usage=None,
        )

        call_count = 0
        captured_kwargs: list[dict] = []

        def create_side_effect(**kwargs) -> MagicMock:
            nonlocal call_count
            call_count += 1
            captured_kwargs.append(deepcopy(kwargs))
            if call_count == MAX_TOOL_ITERATIONS:
                last_msg = kwargs["messages"][-1]
                assert "maximum number of tool call iterations" in last_msg.get(
                    "content", ""
                ), (
                    f"Iteration {call_count}: last_msg content = {last_msg.get('content')!r}"
                )
            mock_stream = MagicMock()

            async def async_gen():
                for item in [chunk, chunk_with_finish]:
                    yield item

            mock_stream.__aiter__ = MagicMock(return_value=async_gen())
            return mock_stream

        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            side_effect=create_side_effect
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[
            conversation.AssistantContent | conversation.ToolResultContent, None
        ]:
            # Read the model stream like the real ChatLog does
            async for _ in stream_gen:
                pass
            assistant = MockContent(
                content="",
                tool_calls=[
                    llm.ToolInput(
                        id="call_1",
                        tool_name="test_fn",
                        tool_args={"arg": "val"},
                        external=True,
                    )
                ],
            )
            yield assistant
            chat_log.content.append(assistant)
            error_content = conversation.ToolResultContent(
                agent_id="test_agent",
                tool_call_id="call_1",
                tool_name="test_fn",
                result=llm.ToolResult(data={"error": "tool failed"}),
            )
            yield error_content
            chat_log.content.append(error_content)

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.content = []

        def get_unresponded():
            return chat_log.content and chat_log.content[-1].role == "tool_result"

        chat_log.unresponded_tool_results = property(get_unresponded)

        model_args = {"model": "test", "messages": []}

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        assert call_count == MAX_TOOL_ITERATIONS

        last_call = captured_kwargs[-1]
        assert call_count == MAX_TOOL_ITERATIONS, (
            f"Expected {MAX_TOOL_ITERATIONS} calls, got {call_count}"
        )
        assert last_call["tool_choice"] == "none"

        last_message = last_call["messages"][-1]
        assert last_message["role"] == "tool"
        directive = (
            "\n\nYou have reached the maximum number of tool call iterations. "
            "You must now provide your final response directly to the user "
            "without calling any more tools."
        )
        assert last_message["content"] == '{"error": "tool failed"}' + directive, (
            f"Got: {last_message['content']!r}"
        )

        for i in range(MAX_TOOL_ITERATIONS - 1):
            assert captured_kwargs[i].get("tool_choice") != "none"


class TestInjectStopDirective:
    """Test _inject_stop_directive static method."""

    def test_empty_messages(self):
        """Test empty message list is returned unchanged."""
        messages: list[dict] = []
        result = LocalAiConversationEntity._inject_stop_directive(messages)
        assert result == []

    def test_no_last_tool_message(self):
        """Test when last message is not a tool message, list is returned unchanged."""
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]
        result = LocalAiConversationEntity._inject_stop_directive(messages)
        assert result == messages

    def test_with_empty_tool_content(self):
        """Test directive appended to empty tool content."""
        messages = [
            {"role": "tool", "tool_call_id": "1", "tool_name": "fn", "content": ""}
        ]
        result = LocalAiConversationEntity._inject_stop_directive(messages)
        directive = (
            "\n\nYou have reached the maximum number of tool call iterations. "
            "You must now provide your final response directly to the user "
            "without calling any more tools."
        )
        assert result[0]["content"] == directive

    def test_with_existing_tool_content(self):
        """Test directive appended after existing tool content."""
        messages = [
            {
                "role": "tool",
                "tool_call_id": "1",
                "tool_name": "fn",
                "content": "Previous result",
            }
        ]
        result = LocalAiConversationEntity._inject_stop_directive(messages)
        directive = (
            "\n\nYou have reached the maximum number of tool call iterations. "
            "You must now provide your final response directly to the user "
            "without calling any more tools."
        )
        assert result[0]["content"] == "Previous result" + directive


class TestTemperatureOptIn:
    """Temperature is only sent when explicitly configured."""

    @staticmethod
    def _make_chat_log() -> MagicMock:
        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.content = []
        chat_log.llm_api = None
        chat_log.conversation_id = "conv-1"
        return chat_log

    async def test_temperature_omitted_when_unset(
        self,
        mock_conversation_entity: conversation.ConversationAgent,
        mock_config_entry,
    ):
        from homeassistant.config_entries import ConfigSubentry

        entity = mock_conversation_entity
        # Create a new subentry without CONF_TEMPERATURE
        new_subentry = ConfigSubentry(
            subentry_id="test_conversation_subentry_id",
            subentry_type="conversation",
            title="Conversation Agent",
            data=MappingProxyType({"model": "test-model"}),
            unique_id=None,
        )
        mock_config_entry._subentries = {"test_conversation_subentry_id": new_subentry}
        entity.subentry = new_subentry

        captured: dict = {}

        async def fake_loop(client, model_args, *args, **kwargs):
            captured.update(model_args)

        with patch.object(entity, "_run_agent_loop", side_effect=fake_loop):
            await entity._async_handle_chat_log(self._make_chat_log())

        assert "temperature" not in captured

    async def test_temperature_sent_when_set(
        self,
        mock_conversation_entity: conversation.ConversationAgent,
        mock_config_entry,
    ):
        from homeassistant.config_entries import ConfigSubentry

        entity = mock_conversation_entity
        # Create a new subentry with CONF_TEMPERATURE set
        new_subentry = ConfigSubentry(
            subentry_id="test_conversation_subentry_id",
            subentry_type="conversation",
            title="Conversation Agent",
            data=MappingProxyType({"model": "test-model", CONF_TEMPERATURE: 0.6}),
            unique_id=None,
        )
        mock_config_entry._subentries = {"test_conversation_subentry_id": new_subentry}
        entity.subentry = new_subentry

        captured: dict = {}

        async def fake_loop(client, model_args, *args, **kwargs):
            captured.update(model_args)

        with patch.object(entity, "_run_agent_loop", side_effect=fake_loop):
            await entity._async_handle_chat_log(self._make_chat_log())

        assert captured["temperature"] == 0.6

    async def test_temperature_zero_is_still_sent(
        self,
        mock_conversation_entity: conversation.ConversationAgent,
        mock_config_entry,
    ):
        """An explicit temperature of 0 is falsy but must still be sent."""
        from homeassistant.config_entries import ConfigSubentry

        entity = mock_conversation_entity
        # Create a new subentry with CONF_TEMPERATURE explicitly set to 0
        new_subentry = ConfigSubentry(
            subentry_id="test_conversation_subentry_id",
            subentry_type="conversation",
            title="Conversation Agent",
            data=MappingProxyType({"model": "test-model", CONF_TEMPERATURE: 0}),
            unique_id=None,
        )
        mock_config_entry._subentries = {"test_conversation_subentry_id": new_subentry}
        entity.subentry = new_subentry

        captured: dict = {}

        async def fake_loop(client, model_args, *args, **kwargs):
            captured.update(model_args)

        with patch.object(entity, "_run_agent_loop", side_effect=fake_loop):
            await entity._async_handle_chat_log(self._make_chat_log())

        assert captured["temperature"] == 0


class TestFormatStructuredOutputName:
    """The json_schema name must be API-safe."""

    def test_spaces_are_slugified(self):
        result = _format_structured_output("my_test task", vol.Schema({}), None)
        assert result["name"] == "my_test_task"

    def test_name_capped_at_64_chars(self):
        long_name = "a" * 200
        result = _format_structured_output(long_name, vol.Schema({}), None)
        assert len(result["name"]) <= 64

    def test_empty_name_falls_back_to_default(self):
        """Empty names must produce a non-empty slug matching ^[a-zA-Z0-9_-]+$."""
        result = _format_structured_output("", vol.Schema({}), None)
        assert result["name"] == "task"
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", result["name"])

    def test_whitespace_only_name_is_api_safe(self):
        """Whitespace-only names must produce a non-empty, API-safe slug."""
        result = _format_structured_output("   ", vol.Schema({}), None)
        assert result["name"] != ""
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", result["name"])


class TestGenerationEventEmission:
    """Test local_openai_llm_generation_complete event emission."""

    async def test_single_iteration_event_payload(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test event fires with correct payload on single iteration."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="hi", role="assistant"),
                    finish_reason="stop",
                )
            ],
        )
        # include_usage sends the usage in a final chunk with no choices.
        usage_chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[],
            usage=CompletionUsage(
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
            ),
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk
            yield usage_chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="hi"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(conversation_id="conv-123"),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        data = captured_events[0]
        assert data["type"] == "generation_complete"
        assert data["model"] == "test-model"
        assert data["iteration"] == 1
        assert data["conversation_id"] == "conv-123"
        assert data["entity_id"] == entity.entity_id
        assert data["content"] == "hi"
        assert data["token_metadata"]["prompt_tokens"] == 100
        assert data["token_metadata"]["completion_tokens"] == 50
        assert data["token_metadata"]["total_tokens"] == 150
        assert data["token_metadata"]["time_to_first_token_ms"] is not None
        assert data["token_metadata"]["time_to_first_token_ms"] >= 0
        assert data["tools_called"] == []

    async def test_multi_iteration_event_fires_per_iteration(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test event fires once per iteration with correct iteration number."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="call_1",
                                type="function",
                                function=ChoiceDeltaToolCallFunction(
                                    name="test_fn",
                                    arguments='{"arg": "val"}',
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=200,
                completion_tokens=30,
                total_tokens=230,
            ),
        )

        call_count = 0

        def create_side_effect(**kwargs) -> MagicMock:
            nonlocal call_count
            call_count += 1
            mock_stream = MagicMock()

            async def async_gen():
                yield chunk

            mock_stream.__aiter__ = MagicMock(return_value=async_gen())
            return mock_stream

        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            side_effect=create_side_effect
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            # very rarely, test would flake as events came in out of order. Lets not flood the event bus all at once
            await asyncio.sleep(0.1)

            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.content = []

        def get_unresponded():
            return chat_log.content and chat_log.content[-1].role == "tool_result"

        chat_log.unresponded_tool_results = property(get_unresponded)

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="hi"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(conversation_id="conv-456"),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == MAX_TOOL_ITERATIONS

        for i, data in enumerate(captured_events):
            assert data["type"] == "generation_complete"
            assert data["iteration"] == i + 1
            assert data["model"] == "test-model"
            assert data["conversation_id"] == "conv-456"
            assert data["token_metadata"]["time_to_first_token_ms"] is not None
            assert data["token_metadata"]["time_to_first_token_ms"] >= 0

    async def test_tools_called_in_event(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test tools_called array is populated when tool calls are made."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        tool_call_1 = ChoiceDeltaToolCall(
            index=0,
            id="call_1",
            type="function",
            function=ChoiceDeltaToolCallFunction(
                name="get_weather",
                arguments='{"location": "NYC"}',
            ),
        )
        tool_call_2 = ChoiceDeltaToolCall(
            index=1,
            id="call_2",
            type="function",
            function=ChoiceDeltaToolCallFunction(
                name="check_calendar",
                arguments='{"date": "2024-01-01"}',
            ),
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[tool_call_1, tool_call_2],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=150,
                completion_tokens=40,
                total_tokens=190,
            ),
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="hi"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        assert captured_events[0]["tools_called"] == ["get_weather", "check_calendar"]

    async def test_missing_usage_provides_none_tokens(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test event still fires with None token fields when usage is missing."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="hi", role="assistant"),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="hi"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        assert captured_events[0]["token_metadata"].get("prompt_tokens") is None
        assert (
            captured_events[0]["token_metadata"]["time_to_first_token_ms"] is not None
        )
        assert captured_events[0]["token_metadata"]["time_to_first_token_ms"] >= 0

    async def test_llamacpp_timings_fallback(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test llama.cpp timings are used when usage is missing."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        timings = {
            "prompt_n": 50,
            "predicted_n": 25,
            "total_tokens": 75,
            "prompt_ms": 100,
            "prompt_per_token_ms": 2.0,
            "prompt_per_second": 0.5,
            "predicted_ms": 200,
            "predicted_per_token_ms": 8.0,
            "predicted_per_second": 0.125,
        }

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="hi", role="assistant"),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )
        chunk.timings = timings

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="hi"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        assert captured_events[0]["token_metadata"].get("prompt_tokens") is None
        assert (
            captured_events[0]["token_metadata"]["time_to_first_token_ms"] is not None
        )
        assert captured_events[0]["token_metadata"]["time_to_first_token_ms"] >= 0
        assert captured_events[0]["token_metadata"]["prompt_ms"] == 100
        assert captured_events[0]["token_metadata"]["predicted_ms"] == 200
        assert captured_events[0]["token_metadata"]["prompt_n"] == 50
        assert captured_events[0]["token_metadata"]["predicted_n"] == 25

    async def test_no_tool_calls_empty_array(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test tools_called is empty array when no tool calls are made."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="no tools here", role="assistant"),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=50,
                completion_tokens=20,
                total_tokens=70,
            ),
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            yield MockContent(content="no tools here")

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="hi"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        assert captured_events[0]["tools_called"] == []

    async def test_content_extracted_from_chat_log(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test text content is read from chat_log.content."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="streamed", role="assistant"),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            yield MockContent(content="extracted content")

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="extracted content"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        assert captured_events[0]["content"] == "extracted content"

    async def test_tool_call_response_null_content(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Test content is null when response is tool calls only."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        tool_call = ChoiceDeltaToolCall(
            index=0,
            id="call_1",
            type="function",
            function=ChoiceDeltaToolCallFunction(
                name="weather_fn",
                arguments="{}",
            ),
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[tool_call],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=1200,
                completion_tokens=85,
                total_tokens=1285,
            ),
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        assert captured_events[0]["content"] is None
        assert captured_events[0]["token_metadata"]["prompt_tokens"] == 1200
        assert captured_events[0]["token_metadata"]["completion_tokens"] == 85
        assert captured_events[0]["token_metadata"]["total_tokens"] == 1285
        assert (
            captured_events[0]["token_metadata"]["time_to_first_token_ms"] is not None
        )
        assert captured_events[0]["token_metadata"]["time_to_first_token_ms"] >= 0
        assert captured_events[0]["tools_called"] == ["weather_fn"]

    async def test_usage_details_serializable_in_event_payload(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Usage detail models must be plain dicts so the recorder can JSON-serialize the event."""
        entity = mock_conversation_entity

        captured_events: list[dict] = []

        def capture_event(event):
            captured_events.append(event.data)

        entity.hass.bus.async_listen(
            "local_openai_llm_generation_complete", capture_event
        )

        chunk = ChatCompletionChunk(
            id="test",
            created=0,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content="hi", role="assistant"),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                completion_tokens_details=CompletionTokensDetails(
                    reasoning_tokens=20,
                    text_tokens=30,
                ),
                prompt_tokens_details=PromptTokensDetails(
                    cached_tokens=10,
                    text_tokens=90,
                ),
            ),
        )

        mock_stream = MagicMock()

        async def async_gen():
            yield chunk

        mock_stream.__aiter__ = MagicMock(return_value=async_gen())
        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            return_value=mock_stream
        )

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[MockContent, None]:
            async for delta in stream_gen:
                yield MockContent(content=delta.get("content", ""))

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.async_add_delta_content_stream = stream_content
        chat_log.unresponded_tool_results = []
        chat_log.content = []

        model_args = {"model": "test-model", "messages": []}
        chat_log.content.append(MockContent(content="hi"))

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            model_args,
            chat_log,
            context=AgentContext(),
        )

        await hass.async_block_till_done()

        assert len(captured_events) == 1
        data = captured_events[0]
        metadata = data["token_metadata"]
        assert metadata["completion_tokens_details"] == {
            "reasoning_tokens": 20,
            "text_tokens": 30,
        }
        assert metadata["prompt_tokens_details"] == {
            "cached_tokens": 10,
            "text_tokens": 90,
        }
        json.dumps(data)


class TestEmptyResponseAfterToolResults:
    """An empty generation after tool results is retried once, then fails."""

    @staticmethod
    def _wire(entity, turns: list[str]):
        """Wire mocks; each turn is "tool", "empty" or answer text.

        The fake ChatLog reads the model stream through the integration's own
        transform, as the real one does, so GenerationMetadata sees the output.
        """
        calls = 0

        def chunk(delta: ChoiceDelta, finish: str | None) -> ChatCompletionChunk:
            return ChatCompletionChunk(
                id="test",
                created=0,
                model="test",
                object="chat.completion.chunk",
                choices=[Choice(index=0, delta=delta, finish_reason=finish)],
            )

        def create_side_effect(**kwargs) -> MagicMock:
            nonlocal calls
            turn = turns[calls]
            calls += 1
            if turn == "tool":
                items = [
                    chunk(
                        ChoiceDelta(
                            role="assistant",
                            tool_calls=[
                                ChoiceDeltaToolCall(
                                    index=0,
                                    id="call_1",
                                    type="function",
                                    function=ChoiceDeltaToolCallFunction(
                                        name="test_fn", arguments="{}"
                                    ),
                                )
                            ],
                        ),
                        "tool_calls",
                    )
                ]
            elif turn == "empty":
                items = [chunk(ChoiceDelta(role="assistant"), "stop")]
            else:
                items = [chunk(ChoiceDelta(role="assistant", content=turn), "stop")]

            async def async_gen():
                for item in items:
                    yield item

            stream = MagicMock()
            stream.__aiter__ = MagicMock(return_value=async_gen())
            return stream

        entity.entry.runtime_data.chat.completions.create = AsyncMock(
            side_effect=create_side_effect
        )

        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.content = []

        async def stream_content(
            entity_id, stream_gen
        ) -> AsyncGenerator[
            conversation.AssistantContent | conversation.ToolResultContent, None
        ]:
            async for delta in stream_gen:
                if delta.get("tool_calls"):
                    assistant = MockContent(content="", tool_calls=delta["tool_calls"])
                    yield assistant
                    chat_log.content.append(assistant)
                    result = conversation.ToolResultContent(
                        agent_id="test_agent",
                        tool_call_id="call_1",
                        tool_name="test_fn",
                        result=llm.ToolResult(data={"ok": True}),
                    )
                    yield result
                    chat_log.content.append(result)
                elif delta.get("content"):
                    assistant = MockContent(content=delta["content"])
                    yield assistant
                    chat_log.content.append(assistant)

        chat_log.async_add_delta_content_stream = stream_content
        type(chat_log).unresponded_tool_results = PropertyMock(
            side_effect=lambda: (
                bool(chat_log.content) and chat_log.content[-1].role == "tool_result"
            )
        )
        return chat_log, lambda: calls

    async def test_empty_twice_fails(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """Two empty generations in a row fail instead of looping to the cap."""
        entity = mock_conversation_entity
        chat_log, calls = self._wire(entity, ["tool", "empty", "empty", "never"])

        with pytest.raises(HomeAssistantError, match="empty response"):
            await entity._run_agent_loop(
                entity.entry.runtime_data,
                {"model": "test", "messages": []},
                chat_log,
                context=AgentContext(),
            )
        assert calls() == 3

    async def test_empty_then_answer_on_retry(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """A single empty generation is retried once."""
        entity = mock_conversation_entity
        chat_log, calls = self._wire(entity, ["tool", "empty", "All done."])

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            {"model": "test", "messages": []},
            chat_log,
            context=AgentContext(),
        )
        assert calls() == 3
        assert chat_log.content[-1].content == "All done."

    async def test_retry_budget_rearms_after_recovery(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
    ):
        """A successful turn after an empty retry re-arms the retry budget."""
        entity = mock_conversation_entity
        chat_log, calls = self._wire(
            entity, ["tool", "empty", "tool", "empty", "All done."]
        )

        await entity._run_agent_loop(
            entity.entry.runtime_data,
            {"model": "test", "messages": []},
            chat_log,
            context=AgentContext(),
        )
        assert calls() == 5
        assert chat_log.content[-1].content == "All done."


class TestResolveParallelToolCalls:
    """Tests for resolve_parallel_tool_calls."""

    def test_enabled_string_is_true(self) -> None:
        """The 'enabled' selection resolves to True."""
        assert resolve_parallel_tool_calls("enabled") is True

    def test_disabled_string_is_false(self) -> None:
        """The 'disabled' selection resolves to False."""
        assert resolve_parallel_tool_calls("disabled") is False

    def test_unset_omits_value(self) -> None:
        """An unset value resolves to None so nothing is sent."""
        assert resolve_parallel_tool_calls(None) is None

    def test_unknown_value_omits(self) -> None:
        """An unrecognized value resolves to None so nothing is sent."""
        assert resolve_parallel_tool_calls("nonsense") is None


class TestParallelToolCallsOptIn:
    """parallel_tool_calls is omitted when unset and sent when explicitly set."""

    @staticmethod
    def _make_chat_log() -> MagicMock:
        chat_log = MagicMock(spec=conversation.ChatLog)
        chat_log.content = []
        chat_log.llm_api = None
        chat_log.conversation_id = "conv-1"
        return chat_log

    async def test_omitted_when_unset(
        self,
        mock_conversation_entity: conversation.ConversationAgent,
    ) -> None:
        """Unset (None) means the value is not sent at all."""
        entity = mock_conversation_entity
        captured: dict = {}

        async def fake_loop(client, model_args, *args, **kwargs):
            captured.update(model_args)

        with patch.object(entity, "_run_agent_loop", side_effect=fake_loop):
            await entity._async_handle_chat_log(
                self._make_chat_log(), parallel_tool_calls=None
            )

        assert "parallel_tool_calls" not in captured

    async def test_sent_when_enabled(
        self,
        mock_conversation_entity: conversation.ConversationAgent,
    ) -> None:
        """An explicit True (enabled) is sent."""
        entity = mock_conversation_entity
        captured: dict = {}

        async def fake_loop(client, model_args, *args, **kwargs):
            captured.update(model_args)

        with patch.object(entity, "_run_agent_loop", side_effect=fake_loop):
            await entity._async_handle_chat_log(
                self._make_chat_log(), parallel_tool_calls=True
            )

        assert captured["parallel_tool_calls"] is True

    async def test_sent_when_disabled(
        self,
        mock_conversation_entity: conversation.ConversationAgent,
    ) -> None:
        """An explicit False (disabled) is sent."""
        entity = mock_conversation_entity
        captured: dict = {}

        async def fake_loop(client, model_args, *args, **kwargs):
            captured.update(model_args)

        with patch.object(entity, "_run_agent_loop", side_effect=fake_loop):
            await entity._async_handle_chat_log(
                self._make_chat_log(), parallel_tool_calls=False
            )

        assert captured["parallel_tool_calls"] is False


class TestConvertEmptyAssistantReply:
    """An assistant turn without text or tool calls must not send null content."""

    @pytest.mark.parametrize("thinking_content", [None, "Only reasoning."])
    async def test_empty_reply_sends_empty_string(
        self,
        hass: HomeAssistant,
        mock_conversation_entity: conversation.ConversationAgent,
        thinking_content: str | None,
    ):
        """Ollama rejects an assistant message with null content and no tool calls."""
        entity: LocalAiConversationEntity = mock_conversation_entity
        content = MockContent(content=None, thinking_content=thinking_content)

        message = await entity._convert_content_to_chat_message(content)

        assert message == {"role": "assistant", "content": ""}
