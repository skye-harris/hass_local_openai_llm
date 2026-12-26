"""Conversation prompt warmup and overlapping first turns."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import conversation
from homeassistant.components.intent import async_register_timer_handler
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.core import Context
from homeassistant.setup import async_setup_component

from custom_components.local_openai.config_flow import ConversationFlowHandler
from custom_components.local_openai.const import (
    CONF_ALWAYS_CONTINUE_CONVERSATION,
    CONF_CHAT_TEMPLATE_KWARGS,
    CONF_CHAT_TEMPLATE_OPTS,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTENT_INJECTION_METHODS,
    CONF_CONTEXT_INJECTION_OPTS,
    CONF_CONTEXT_INJECTION_TEMPLATE,
    CONF_PROMPT_WARMUP,
    CONF_REQUEST_BODY_OPTS,
    CONF_REQUEST_BODY_PARAMETERS,
)
from custom_components.local_openai.conversation import LocalAiConversationEntity
from custom_components.local_openai.entity import PromptWarmup


@pytest.fixture
def agent(
    mock_conversation_entity: LocalAiConversationEntity,
) -> LocalAiConversationEntity:
    """Enable warmup with a rendered prompt, a tool and custom request options."""
    entity = mock_conversation_entity
    entity.entity_id = "conversation.test"
    entity.subentry = replace(
        entity.subentry,
        data={
            **entity.options,
            CONF_PROMPT_WARMUP: True,
            CONF_PROMPT: "Language {{ llm_context.language }}",
            CONF_ALWAYS_CONTINUE_CONVERSATION: True,
            CONF_CHAT_TEMPLATE_OPTS: {
                CONF_CHAT_TEMPLATE_KWARGS: [
                    {"Key": "enable_thinking", "Value": "{{ false }}"}
                ],
            },
            CONF_REQUEST_BODY_OPTS: {
                CONF_REQUEST_BODY_PARAMETERS: [
                    {"Key": key, "Value": "100"}
                    for key in ("max_tokens", "max_completion_tokens", "n")
                ],
            },
        },
    )
    entity.entry.runtime_data.with_options.return_value.chat.completions.create = (
        AsyncMock()
    )
    return entity


async def test_warmup_settings(
    mock_conversation_entity: LocalAiConversationEntity,
) -> None:
    """Allow warmup without a permanent source device."""
    flow = ConversationFlowHandler()
    flow.hass = mock_conversation_entity.hass
    entry = mock_conversation_entity.entry
    entry.runtime_data.models.list = AsyncMock(return_value=MagicMock(data=[]))
    with patch.object(flow, "_get_entry", return_value=entry):
        schema = await flow.get_schema()
    markers = {str(key): key for key in schema.schema}
    assert markers[CONF_PROMPT_WARMUP].default() is False
    assert "prompt_warmup_device" not in markers


async def test_disabled_by_default(
    mock_conversation_entity: LocalAiConversationEntity,
) -> None:
    """Existing agents never send an extra request."""
    await mock_conversation_entity.async_prepare("en")
    mock_conversation_entity.entry.runtime_data.with_options.assert_not_called()


async def test_no_admin_warmup(agent: LocalAiConversationEntity) -> None:
    """An anonymous preparation cannot request an admin-only tool provider."""
    agent.subentry = replace(
        agent.subentry, data={**agent.options, CONF_LLM_HASS_API: ["admin"]}
    )
    with patch(
        "custom_components.local_openai.conversation.llm.async_get_apis",
        return_value=[MagicMock(id="admin", requires_admin=True)],
    ):
        await agent.async_prepare("en")
    agent.entry.runtime_data.with_options.assert_not_called()


async def test_warmup_request(agent: LocalAiConversationEntity) -> None:
    """Keep templates and tools, but ignore any output and cap generation."""
    client = agent.entry.runtime_data
    create = client.with_options.return_value.chat.completions.create
    with patch.object(agent, "_run_agent_loop") as loop:
        await agent.async_prepare("fr")
        loop.assert_not_called()
    client.with_options.assert_called_once_with(max_retries=0)
    create.assert_awaited_once()
    args = create.call_args.kwargs
    assert args["model"] == "test-model"
    assert args["messages"][0]["content"].startswith("Language fr")
    assert args["messages"][1:] == [{"role": "user", "content": ""}]
    assert [tool["function"]["name"] for tool in args["tools"]] == ["stop_talking"]
    assert args["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert args["stream"] is False
    assert args["max_tokens"] == 1


@pytest.mark.parametrize("method", CONF_CONTENT_INJECTION_METHODS)
async def test_warmup_stops_before_turn_context(
    agent: LocalAiConversationEntity, method: str
) -> None:
    """Keep the same tools without inserting the clock before unknown history."""
    assert await async_setup_component(agent.hass, "homeassistant", {})
    assert await async_setup_component(agent.hass, "conversation", {})
    await agent.hass.async_block_till_done()
    agent.subentry = replace(
        agent.subentry,
        data={
            **agent.options,
            CONF_LLM_HASS_API: ["assist"],
            CONF_CONTEXT_INJECTION_OPTS: {
                CONF_CONTENT_INJECTION_METHOD: method,
                CONF_CONTEXT_INJECTION_TEMPLATE: "Current time: {{ now().hour }}",
            },
        },
    )
    await agent.async_prepare("en")
    client = agent.entry.runtime_data.with_options.return_value
    warm = client.chat.completions.create.call_args.kwargs
    assert warm["messages"][1:] == [{"role": "user", "content": ""}]
    assert not any(t["function"]["name"].endswith("GetDateTime") for t in warm["tools"])

    user = conversation.ConversationInput(
        text="again",
        context=Context(),
        language="en",
        agent_id=agent.entity_id,
        conversation_id="actual",
        device_id=None,
        satellite_id=None,
    )
    log = conversation.ChatLog(hass=agent.hass, conversation_id="actual")
    log.content.extend(
        [
            conversation.UserContent(content="hello"),
            conversation.AssistantContent(agent_id=agent.entity_id, content="hi"),
            conversation.UserContent(content=user.text),
        ]
    )
    with (
        patch.object(agent, "_run_agent_loop", return_value=False) as loop,
        patch.object(conversation, "async_get_result_from_chat_log"),
    ):
        await agent._async_handle_message(user, log)  # noqa: SLF001
    real = loop.call_args.args[1]
    assert real["tools"] == warm["tools"]
    assert real["messages"][0] == warm["messages"][0]
    assert real["messages"][2]["content"] == "hi"
    assert "Current time:" in real["messages"][-2]["content"]
    assert real["messages"][-1]["content"][0]["text"] == "again"


async def test_warmup_device_only_affects_preparation(
    agent: LocalAiConversationEntity,
) -> None:
    """A representative speaker can warm timer schemas without granting timers to another device."""
    hass = agent.hass
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "conversation", {})
    await hass.async_block_till_done()
    unregister = async_register_timer_handler(hass, "speaker", MagicMock())
    agent.subentry = replace(
        agent.subentry,
        data={
            **agent.options,
            CONF_LLM_HASS_API: ["assist"],
            CONF_PROMPT: "Device {{ llm_context.device_id }}",
            "prompt_warmup_device": "legacy",
        },
    )
    try:
        await agent.async_prepare("en", device_id="speaker")
        warm = agent.entry.runtime_data.with_options.return_value.chat.completions.create.call_args.kwargs
        assert warm["messages"][0]["content"].startswith("Device speaker")
        assert any(
            t["function"]["name"].endswith("HassStartTimer") for t in warm["tools"]
        )

        user = conversation.ConversationInput(
            text="hello",
            context=Context(),
            language="en",
            agent_id=agent.entity_id,
            conversation_id=None,
            device_id="other",
            satellite_id=None,
        )
        with (
            patch.object(agent, "_run_agent_loop", return_value=False) as loop,
            patch.object(conversation, "async_get_result_from_chat_log"),
        ):
            await agent.async_process(user)
        real = loop.call_args.args[1]
        assert real["messages"][0]["content"].startswith("Device other")
        assert not any(
            t["function"]["name"].endswith("HassStartTimer") for t in real["tools"]
        )
    finally:
        unregister()


@pytest.mark.freeze_time("2026-01-01 12:00:00")
@pytest.mark.parametrize("outcome", ["done", "failed", "cancelled", "timeout"])
async def test_overlapping_turn(agent: LocalAiConversationEntity, outcome: str) -> None:
    """Only a matching turn waits, then runs normally even if preparation fails."""
    entered = asyncio.Event()
    release = asyncio.Event()
    waiting = asyncio.Event()

    async def warm(**_kwargs: object) -> None:
        entered.set()
        await release.wait()
        if outcome == "failed":
            raise TimeoutError

    original_wait = PromptWarmup.async_wait_if_matching

    async def wait(warmup: PromptWarmup, args: dict) -> None:
        waiting.set()
        await original_wait(warmup, args)

    create = agent.entry.runtime_data.with_options.return_value.chat.completions.create
    create.side_effect = warm
    user = conversation.ConversationInput(
        text="hello",
        context=Context(),
        language="en",
        agent_id=agent.entity_id,
        conversation_id="actual",
        device_id=None,
        satellite_id=None,
        extra_system_prompt="Only on the real turn",
    )
    log = conversation.ChatLog(hass=agent.hass, conversation_id="actual")
    log.async_add_user_content(conversation.UserContent(content=user.text))
    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
        prep = tasks.create_task(agent.async_prepare("en"))
        await entered.wait()
        await agent.async_prepare("en")
        create.assert_awaited_once()
        with (
            patch.object(PromptWarmup, "async_wait_if_matching", wait),
            patch(
                "custom_components.local_openai.entity.WARMUP_WAIT_SECONDS",
                0 if outcome == "timeout" else 1,
            ),
            patch.object(agent, "_run_agent_loop", return_value=False) as loop,
            patch.object(conversation, "async_get_result_from_chat_log"),
        ):
            turn = tasks.create_task(agent._async_handle_message(user, log))  # noqa: SLF001
            await waiting.wait()
            loop.assert_not_called()
            if outcome == "cancelled":
                prep.cancel()
            elif outcome != "timeout":
                release.set()
            await turn
            release.set()
            loop.assert_awaited_once()
            args = loop.call_args.args[1]
            assert args["tools"] == create.call_args.kwargs["tools"]
            assert args["messages"][0]["content"].endswith(user.extra_system_prompt)
            assert args["messages"][-1] == {
                "role": "user",
                "content": [{"text": "hello", "type": "text"}],
            }

    create.side_effect = None
    await agent.async_prepare("en")
    assert create.await_count == 2


async def test_different_prefix_does_not_wait() -> None:
    """Skip the wait if the model, system instructions or tools differ."""
    warmup = PromptWarmup("model", "instructions", None)
    args = {
        "model": "model",
        "messages": [{"role": "system", "content": "instructions"}],
    }
    with patch.object(warmup.finished, "wait") as wait:
        await warmup.async_wait_if_matching({**args, "model": "other"})
        await warmup.async_wait_if_matching({**args, "tools": [{"type": "function"}]})
        await warmup.async_wait_if_matching(
            {**args, "messages": [{"role": "system", "content": "other"}]}
        )
        wait.assert_not_awaited()


async def test_simultaneous_devices(agent: LocalAiConversationEntity) -> None:
    """Each preparation can complete or be cancelled independently."""
    pending = {d: asyncio.Event() for d in ("room_a", "room_b", "None")}
    started = {d: asyncio.Event() for d in pending}
    agent.subentry = replace(
        agent.subentry,
        data={
            **agent.options,
            CONF_PROMPT: "Device {{ llm_context.device_id }}",
            "prompt_warmup_device": "room_a",
        },
    )

    async def warm(**args):
        device = args["messages"][0]["content"].split()[1]
        started[device].set()
        await pending[device].wait()

    create = agent.entry.runtime_data.with_options.return_value.chat.completions.create
    create.side_effect = warm
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        room_a = group.create_task(agent.async_prepare("en", device_id="room_a"))
        room_b = group.create_task(agent.async_prepare("en", device_id="room_b"))
        group.create_task(agent.async_prepare("en"))
        await asyncio.gather(*(flag.wait() for flag in started.values()))
        await agent.async_prepare("en", device_id="room_b")
        assert create.await_count == 3
        room_a.cancel()
        pending["None"].set()
        await asyncio.sleep(0)
        assert not room_b.done()
        assert ("en", "room_b") in agent._warmups
        pending["room_b"].set()
    assert not agent._warmups
