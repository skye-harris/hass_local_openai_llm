"""Behavioral tests for native conversation fallback."""

from __future__ import annotations

from collections.abc import AsyncIterator
from copy import deepcopy
from dataclasses import replace
from types import MappingProxyType
from unittest.mock import AsyncMock, patch

import pytest
from custom_components.local_openai.const import CONF_NATIVE_CONVERSATION_FALLBACK
from custom_components.local_openai.conversation import LocalAiConversationEntity
from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import intent
from homeassistant.setup import async_setup_component
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pytest_homeassistant.common import async_mock_service

LLM_REPLY = "Solar panels convert sunlight into electricity."
NATIVE_ERROR = "The operation could not be completed."
LIGHT = "light.test_light"


@pytest.fixture
async def native_agent(hass: HomeAssistant) -> None:
    """Load the real native agent and expose a test light."""
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(
        hass,
        "conversation",
        {"conversation": {"intents": {"TestOperation": ["run test operation"]}}},
    )
    assert await async_setup_component(hass, "intent", {})
    hass.states.async_set(LIGHT, "on", {"friendly_name": "Test light"})
    await hass.async_block_till_done()


@pytest.fixture
def llm_agent(mock_conversation_entity: LocalAiConversationEntity):
    """Configure the integration with a deterministic fake completion server."""
    entity = mock_conversation_entity
    entity.entity_id = "conversation.test_llm"
    requests = []

    async def create(**kwargs: object) -> AsyncIterator[ChatCompletionChunk]:
        requests.append(deepcopy(kwargs["messages"]))

        async def stream() -> AsyncIterator[ChatCompletionChunk]:
            yield ChatCompletionChunk(
                id="test",
                created=0,
                model="test-model",
                object="chat.completion.chunk",
                choices=[
                    Choice(
                        index=0,
                        delta=ChoiceDelta(role="assistant", content=LLM_REPLY),
                        finish_reason="stop",
                    )
                ],
            )

        return stream()

    entity.entry.runtime_data.chat.completions.create = AsyncMock(side_effect=create)
    return entity, requests


async def converse(
    entity: LocalAiConversationEntity,
    text: str,
    conversation_id: str | None = None,
    *,
    context: Context | None = None,
) -> conversation.ConversationResult:
    """Use the public conversation entry point and real HA chat session."""
    return await entity.async_process(
        conversation.ConversationInput(
            text=text,
            context=context or Context(),
            conversation_id=conversation_id,
            language="en",
            agent_id=entity.entity_id,
            device_id=None,
            satellite_id=None,
        )
    )


def configure(entity: LocalAiConversationEntity, enabled: bool | None) -> None:
    """Set the option, or omit it to exercise existing configurations."""
    data = dict(entity.subentry.data)
    if enabled is not None:
        data[CONF_NATIVE_CONVERSATION_FALLBACK] = enabled
    entity.subentry = replace(entity.subentry, data=MappingProxyType(data))


def speech(result: conversation.ConversationResult) -> str:
    """Return the speech that the user would receive."""
    return result.response.speech["plain"]["speech"]


@pytest.mark.usefixtures("native_agent")
async def test_native_state_query_and_contextual_fallback(llm_agent) -> None:
    """Keep a single conversation across LLM, native, and LLM turns."""
    entity, requests = llm_agent
    configure(entity, True)
    question = "is test light on"
    native = await conversation.async_converse(
        entity.hass, question, None, Context(), "en"
    )
    assert native.response.response_type is intent.IntentResponseType.QUERY_ANSWER

    first_question = "what are solar panels"
    first = await converse(entity, first_question)
    assert speech(first) == LLM_REPLY
    assert first.conversation_id
    assert len(requests) == 1

    result = await converse(entity, question, first.conversation_id)
    assert result.conversation_id == first.conversation_id
    assert result.response.response_type is intent.IntentResponseType.QUERY_ANSWER
    assert speech(result) == speech(native)
    assert len(requests) == 1

    followup = "explain how solar panels work"
    fallback = await converse(entity, followup, result.conversation_id)
    assert fallback.conversation_id == result.conversation_id
    assert fallback.response.error_code is None
    assert speech(fallback) == LLM_REPLY
    assert len(requests) == 2
    # Inspect the actual completion request, not the chat log's internal layout.
    messages = requests[-1]
    user_messages = [
        part["text"]
        for message in messages
        if message["role"] == "user"
        for part in message["content"]
    ]
    assert user_messages == [first_question, question, followup]
    assert [
        message["content"]
        for message in messages
        if message["role"] == "assistant" and message.get("content")
    ] == [LLM_REPLY, speech(native)]
    assert messages[-1]["role"] == "user"


@pytest.mark.usefixtures("native_agent")
@pytest.mark.parametrize(
    ("enabled", "native_expected"),
    [(True, True), (False, False), (None, False)],
)
async def test_native_control_is_opt_in(
    hass: HomeAssistant, llm_agent, enabled: bool | None, native_expected: bool
) -> None:
    """Run a native device command only when the option is enabled."""
    entity, requests = llm_agent
    configure(entity, enabled)
    calls = async_mock_service(hass, "light", "turn_off")

    context = Context()
    result = await converse(entity, "turn off test light", context=context)
    await hass.async_block_till_done()
    if native_expected:
        assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
        assert len(calls) == 1
        assert calls[0].data["entity_id"] in (LIGHT, [LIGHT])
        assert calls[0].context.id == context.id
        assert not requests
    else:
        assert not calls
        assert len(requests) == 1
        assert speech(result) == LLM_REPLY


@pytest.mark.usefixtures("native_agent")
@pytest.mark.parametrize(
    ("question", "error_code"),
    [
        (
            "explain how solar panels work",
            intent.IntentResponseErrorCode.NO_INTENT_MATCH,
        ),
        ("turn on nonexistent lamp", intent.IntentResponseErrorCode.NO_VALID_TARGETS),
    ],
)
async def test_recognition_failure_reaches_llm(
    hass: HomeAssistant,
    llm_agent,
    question: str,
    error_code: intent.IntentResponseErrorCode,
) -> None:
    """Fall back for real native recognition errors without poisoning the prompt."""
    entity, requests = llm_agent
    configure(entity, True)
    native = await conversation.async_converse(hass, question, None, Context(), "en")
    assert native.response.error_code is error_code

    result = await converse(entity, question)
    assert result.response.error_code is None
    assert speech(result) == LLM_REPLY
    assert len(requests) == 1
    assert [
        message["role"] for message in requests[0] if message["role"] != "system"
    ] == ["user"]


class FailingOperation(intent.IntentHandler):
    """An intent that performs an action before reporting an error."""

    intent_type = "TestOperation"

    def __init__(self, error_code: intent.IntentResponseErrorCode) -> None:
        """Set the error returned after performing the action."""
        self.error_code = error_code

    async def async_handle(self, intent_obj: intent.Intent) -> intent.IntentResponse:
        """Change the light's state before returning the failure."""
        intent_obj.hass.states.async_set(LIGHT, "off")
        response = intent_obj.create_response()
        response.async_set_error(self.error_code, NATIVE_ERROR)
        return response


@pytest.mark.usefixtures("native_agent")
@pytest.mark.parametrize(
    "error_code",
    [
        intent.IntentResponseErrorCode.NO_VALID_TARGETS,
        intent.IntentResponseErrorCode.FAILED_TO_HANDLE,
        intent.IntentResponseErrorCode.UNKNOWN,
    ],
)
async def test_execution_failure_is_not_retried(
    hass: HomeAssistant, llm_agent, error_code: intent.IntentResponseErrorCode
) -> None:
    """Never send an already attempted action to the LLM for another try."""
    entity, requests = llm_agent
    configure(entity, True)
    intent.async_register(hass, FailingOperation(error_code))

    result = await converse(entity, "run test operation")

    assert hass.states.is_state(LIGHT, "off")
    assert result.response.error_code is error_code
    assert speech(result) == NATIVE_ERROR
    assert not requests


@pytest.mark.usefixtures("native_agent")
async def test_native_agent_error_is_not_a_recognition_failure(
    hass: HomeAssistant, llm_agent
) -> None:
    """Return an unexpected native error, even if no action was recorded."""
    entity, requests = llm_agent
    configure(entity, True)
    native = conversation.async_get_agent(hass)
    with patch.object(
        native, "async_process", side_effect=HomeAssistantError(NATIVE_ERROR)
    ):
        result = await converse(entity, "turn off test light")

    assert result.response.error_code is intent.IntentResponseErrorCode.UNKNOWN
    assert speech(result) == NATIVE_ERROR
    assert not requests
