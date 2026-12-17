"""Tests that intents handled locally are sent under the name of the tool offering them.

With "Prefer handling commands locally", Home Assistant's default agent records the
intents it handles as external tool calls named after the bare intent type
(HassStartTimer), while the LLM is offered the intent as intent__HassStartTimer. A
model copies the undeclared name from the history; a server that only accepts
declared tools then returns the call as text, or the call fails as "Tool not found".
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent, llm

from custom_components.local_openai.const import CONF_MAX_MESSAGE_HISTORY
from custom_components.local_openai.conversation import LocalAiConversationEntity
from custom_components.local_openai.entities.deepseek import DeepSeekConversationEntity
from custom_components.local_openai.entities.google_gemini import (
    GoogleGeminiConversationEntity,
)
from custom_components.local_openai.entities.llama_cpp import (
    LlamaCppConversationEntity,
)
from custom_components.local_openai.entities.localai import (
    LocalAIServerConversationEntity,
)
from custom_components.local_openai.entities.vllm import VllmConversationEntity

# Every server type's conversation entity; several override the message conversion.
ENTITY_CLASSES = [
    LocalAiConversationEntity,
    DeepSeekConversationEntity,
    GoogleGeminiConversationEntity,
    LlamaCppConversationEntity,
    LocalAIServerConversationEntity,
    VllmConversationEntity,
]


class MockSubentry:
    """Mock ConfigSubentry that allows updating data."""

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)

    def __init__(self, data: dict) -> None:
        self.subentry_id = "test_conversation_subentry_id"
        self.subentry_type = "conversation"
        self.title = "Conversation Agent"
        self.data = data
        self.unique_id = None


class StubIntentHandler(intent.IntentHandler):
    """Intent handler with just an intent type."""

    def __init__(self, intent_type: str) -> None:
        self.intent_type = intent_type
        self.description = f"{intent_type} description"

    async def async_handle(self, intent_obj):  # noqa: ANN001, ANN201
        """Not exercised by these tests."""
        raise NotImplementedError


class StubTool(llm.Tool):
    """A tool that is not an intent."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"{name} description"
        self.parameters = vol.Schema({})

    async def async_call(self, hass, tool_input, llm_context):  # noqa: ANN001, ANN201
        """Not exercised by these tests."""
        return {}


def intent_tool(name: str, intent_type: str) -> llm.IntentTool:
    return llm.IntentTool(name, StubIntentHandler(intent_type))


def _make_entity(
    hass: HomeAssistant, entity_class: type, **options: object
) -> LocalAiConversationEntity:
    entry = MagicMock()
    entry.data = {}
    entry.runtime_data = MagicMock()

    entity = entity_class(entry, MockSubentry({CONF_MODEL: "test-model", **options}))
    entity.hass = hass
    return entity


@pytest.fixture
def mock_entity(hass: HomeAssistant) -> LocalAiConversationEntity:
    """Create a conversation entity with no content injection configured."""
    return _make_entity(hass, LocalAiConversationEntity)


def _local_turn(
    tool_name: str, result: dict, *, external: bool = True, call_id: str = "local-1"
) -> list[conversation.Content]:
    """Content the default agent adds for an intent it handled itself."""
    tool_input = llm.ToolInput(
        tool_name=tool_name, tool_args={"minutes": 3}, id=call_id, external=external
    )
    return [
        conversation.UserContent(content="Set a three minute timer."),
        conversation.AssistantContent(
            agent_id="conversation.home_assistant",
            content=None,
            tool_calls=[tool_input],
        ),
        conversation.ToolResultContent(
            agent_id="conversation.home_assistant",
            tool_call_id=call_id,
            tool_name=tool_name,
            result=llm.ToolResult(data=result),
        ),
        conversation.AssistantContent(
            agent_id="conversation.home_assistant", content="Timer started."
        ),
        conversation.UserContent(content="How much is left on that one?"),
    ]


def _intent_result() -> llm.IntentResponseDict:
    return llm.IntentResponseDict(intent.IntentResponse(language="en"))


def _chat_log(tools: list[llm.Tool] | None, content: list) -> MagicMock:
    chat_log = MagicMock()
    if tools is None:
        chat_log.llm_api = None
    else:
        chat_log.llm_api.tools = tools
        chat_log.llm_api.custom_serializer = None
    chat_log.content = [conversation.SystemContent(content="prompt"), *content]
    chat_log.conversation_id = "test-conversation"
    return chat_log


async def _sent_messages(entity, chat_log) -> list[dict]:
    entity._run_agent_loop = AsyncMock()  # noqa: SLF001

    await entity._async_handle_chat_log(chat_log)  # noqa: SLF001

    return entity._run_agent_loop.call_args.args[1]["messages"]  # noqa: SLF001


async def _sent_tool_call_names(entity, chat_log) -> list[str]:
    return [
        call["function"]["name"]
        for message in await _sent_messages(entity, chat_log)
        for call in message.get("tool_calls") or ()
    ]


def _intent_tools(*intent_types: str) -> list[llm.Tool]:
    return [intent_tool(f"intent__{t}", t) for t in intent_types]


@pytest.mark.parametrize("entity_class", ENTITY_CLASSES, ids=lambda c: c.__name__)
async def test_local_intent_sent_under_offered_tool_name(
    hass: HomeAssistant, entity_class: type
) -> None:
    """A bare intent name in the history is sent as the tool that offers it."""
    mock_entity = _make_entity(hass, entity_class)
    tools = [
        intent_tool("intent__HassStartTimer", intent.INTENT_START_TIMER),
        intent_tool("intent__HassTimerStatus", intent.INTENT_TIMER_STATUS),
        StubTool("homeassistant__GetLiveContext"),
    ]
    chat_log = _chat_log(tools, _local_turn("HassStartTimer", _intent_result()))

    assert await _sent_tool_call_names(mock_entity, chat_log) == [
        "intent__HassStartTimer"
    ]
    # The chat log itself is not changed.
    assert chat_log.content[2].tool_calls[0].tool_name == "HassStartTimer"


async def test_namespaced_intent_tool(mock_entity) -> None:
    """An intent tool wrapped by a merged API's namespace is found too."""
    tools = [
        llm.NamespacedTool(
            "assist", intent_tool("HassStartTimer", intent.INTENT_START_TIMER)
        ),
        llm.NamespacedTool("other_api", StubTool("HassStartTimer")),
    ]
    chat_log = _chat_log(tools, _local_turn("HassStartTimer", _intent_result()))

    assert await _sent_tool_call_names(mock_entity, chat_log) == [
        "assist__HassStartTimer"
    ]


async def test_declared_name_is_kept(mock_entity) -> None:
    """A call whose bare name is itself a declared tool is sent unchanged."""
    tools = [
        StubTool("HassStartTimer"),
        intent_tool("intent__HassStartTimer", intent.INTENT_START_TIMER),
    ]
    chat_log = _chat_log(tools, _local_turn("HassStartTimer", _intent_result()))

    assert await _sent_tool_call_names(mock_entity, chat_log) == ["HassStartTimer"]


async def test_first_offered_name_wins(mock_entity) -> None:
    """When several tools offer the intent, the alphabetically first is used."""
    tools = [
        intent_tool("b__intent__HassStartTimer", intent.INTENT_START_TIMER),
        intent_tool("a__intent__HassStartTimer", intent.INTENT_START_TIMER),
    ]
    chat_log = _chat_log(tools, _local_turn("HassStartTimer", _intent_result()))

    assert await _sent_tool_call_names(mock_entity, chat_log) == [
        "a__intent__HassStartTimer"
    ]


async def test_llm_tool_call_is_kept(mock_entity) -> None:
    """The LLM's own (not external) tool calls are never renamed."""
    tools = [intent_tool("intent__HassStartTimer", intent.INTENT_START_TIMER)]
    chat_log = _chat_log(
        tools, _local_turn("HassStartTimer", _intent_result(), external=False)
    )

    assert await _sent_tool_call_names(mock_entity, chat_log) == ["HassStartTimer"]


async def test_non_intent_external_call_is_kept(mock_entity) -> None:
    """An external call whose result is not an intent response is sent unchanged."""
    tools = [intent_tool("intent__HassStartTimer", intent.INTENT_START_TIMER)]
    chat_log = _chat_log(
        tools, _local_turn("HassStartTimer", {"response": "Started by a trigger"})
    )

    assert await _sent_tool_call_names(mock_entity, chat_log) == ["HassStartTimer"]


async def test_intent_not_offered_is_kept(mock_entity) -> None:
    """An intent the LLM is not offered keeps its name; there is nothing to map to."""
    tools = [intent_tool("intent__HassTurnOn", intent.INTENT_TURN_ON)]
    chat_log = _chat_log(tools, _local_turn("HassStartTimer", _intent_result()))

    assert await _sent_tool_call_names(mock_entity, chat_log) == ["HassStartTimer"]


async def test_without_llm_api(mock_entity) -> None:
    """Without an LLM API no tools are offered and nothing is renamed."""
    chat_log = _chat_log(None, _local_turn("HassStartTimer", _intent_result()))

    assert await _sent_tool_call_names(mock_entity, chat_log) == ["HassStartTimer"]


async def test_several_local_turns_and_calls(mock_entity) -> None:
    """Each local call is renamed by its own id, across turns and within one message."""
    content = [
        *_local_turn("HassStartTimer", _intent_result(), call_id="timer"),
        conversation.AssistantContent(
            agent_id="conversation.home_assistant",
            content=None,
            tool_calls=[
                llm.ToolInput(
                    tool_name="HassTurnOn", tool_args={}, id="on", external=True
                ),
                llm.ToolInput(
                    tool_name="HassTurnOff", tool_args={}, id="off", external=True
                ),
            ],
        ),
        *[
            conversation.ToolResultContent(
                agent_id="conversation.home_assistant",
                tool_call_id=call_id,
                tool_name=name,
                result=llm.ToolResult(data=_intent_result()),
            )
            for call_id, name in (("on", "HassTurnOn"), ("off", "HassTurnOff"))
        ],
        conversation.UserContent(content="And now?"),
    ]
    tools = _intent_tools(
        intent.INTENT_START_TIMER, intent.INTENT_TURN_ON, intent.INTENT_TURN_OFF
    )
    chat_log = _chat_log(tools, content)

    assert await _sent_tool_call_names(mock_entity, chat_log) == [
        "intent__HassStartTimer",
        "intent__HassTurnOn",
        "intent__HassTurnOff",
    ]


async def test_only_tool_call_names_change(hass: HomeAssistant) -> None:
    """Apart from the renamed calls, the request is the same as without renaming."""
    content = _local_turn("HassStartTimer", _intent_result())
    renamed = await _sent_messages(
        _make_entity(hass, LocalAiConversationEntity),
        _chat_log(_intent_tools(intent.INTENT_START_TIMER), content),
    )
    plain = await _sent_messages(
        _make_entity(hass, LocalAiConversationEntity),
        _chat_log(_intent_tools(intent.INTENT_TURN_ON), content),
    )

    assert renamed[2]["tool_calls"][0]["function"]["name"] == "intent__HassStartTimer"
    renamed[2]["tool_calls"][0]["function"]["name"] = "HassStartTimer"
    assert renamed == plain
    assert [m["role"] for m in plain] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert plain[3]["tool_call_id"] == plain[2]["tool_calls"][0]["id"]


async def test_rename_with_history_trimming(hass: HomeAssistant) -> None:
    """Trimmed rounds drop out; the local call in a kept round is still renamed."""
    entity = _make_entity(
        hass, LocalAiConversationEntity, **{CONF_MAX_MESSAGE_HISTORY: 1}
    )
    old_round = _local_turn("HassStartTimer", _intent_result(), call_id="old")[:-1]
    content = [
        *old_round,
        *_local_turn("HassTurnOn", _intent_result(), call_id="kept"),
    ]
    tools = _intent_tools(intent.INTENT_START_TIMER, intent.INTENT_TURN_ON)

    messages = await _sent_messages(entity, _chat_log(tools, content))

    assert [
        (call["id"], call["function"]["name"])
        for message in messages
        for call in message.get("tool_calls") or ()
    ] == [("kept", "intent__HassTurnOn")]
