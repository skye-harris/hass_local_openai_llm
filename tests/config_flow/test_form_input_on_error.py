"""Tests that config flow forms keep the entered values after an error."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from types import MappingProxyType
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import voluptuous as vol
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_MODEL, CONF_PROMPT
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType, section
from openai import OpenAIError

from custom_components.local_openai.config_flow import (
    REQUEST_BODY_PARAMETER_RESERVED,
    AITaskDataFlowHandler,
    ConversationFlowHandler,
    LocalAiConfigFlow,
    LocalAiSubentryFlowHandler,
)
from custom_components.local_openai.const import (
    CONF_AI_TASK_SUPPORTED_ATTRIBUTES,
    CONF_AI_TASK_TOOLS_SECTION,
    CONF_BASE_URL,
    CONF_CHAT_TEMPLATE_KWARGS,
    CONF_CHAT_TEMPLATE_OPTS,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTENT_INJECTION_METHOD_TOOL,
    CONF_CONTEXT_INJECTION_OPTS,
    CONF_CUSTOM_HEADERS,
    CONF_PARALLEL_TOOL_CALLS,
    CONF_PARALLEL_TOOL_CALLS_DISABLED,
    CONF_PASS_SESSION_ID,
    CONF_REQUEST_BODY_OPTS,
    CONF_REQUEST_BODY_PARAMETERS,
    CONF_SERVER_HEADERS,
    CONF_SERVER_NAME,
    CONF_SERVER_OPTIONS,
    CONF_SERVER_TYPE,
    CONF_STRIP_EMOJIS,
    CONF_TEMPERATURE,
    CONF_WEAVIATE_API_KEY,
    CONF_WEAVIATE_CLASS_NAME,
    CONF_WEAVIATE_HOST,
    CONF_WEAVIATE_OPTIONS,
    SERVER_TYPE_GENERIC,
    SERVER_TYPE_LLAMACPP,
)
from custom_components.local_openai.weaviate import WeaviateError

CONFIG_FLOW = "custom_components.local_openai.config_flow"

SERVER_INPUT = {
    CONF_SERVER_NAME: "Test Server",
    CONF_BASE_URL: "http://localhost:8080/v1",
    CONF_API_KEY: "test-key",
    CONF_SERVER_TYPE: SERVER_TYPE_LLAMACPP,
    CONF_SERVER_OPTIONS: {CONF_PASS_SESSION_ID: True},
    CONF_WEAVIATE_OPTIONS: {
        CONF_WEAVIATE_HOST: "http://localhost:8081",
        CONF_WEAVIATE_API_KEY: "weaviate-key",
    },
    CONF_CUSTOM_HEADERS: {
        CONF_SERVER_HEADERS: [{"Key": "X-Test", "Value": "abc"}],
    },
}

STORED_SERVER_DATA = {
    CONF_SERVER_NAME: "Old Server",
    CONF_BASE_URL: "http://localhost:9090/v1",
    CONF_API_KEY: "",
    CONF_SERVER_TYPE: SERVER_TYPE_GENERIC,
}

# Both subentry inputs carry a reserved request body parameter, so the step
# shows the form again with an error.
RESERVED_REQUEST_BODY = {
    CONF_REQUEST_BODY_PARAMETERS: [{"Key": "messages", "Value": "[]"}],
}

CONVERSATION_INPUT = {
    CONF_MODEL: "test-model",
    CONF_PROMPT: "You are a test assistant.",
    CONF_LLM_HASS_API: ["assist"],
    CONF_PARALLEL_TOOL_CALLS: CONF_PARALLEL_TOOL_CALLS_DISABLED,
    CONF_STRIP_EMOJIS: True,
    CONF_TEMPERATURE: 0.5,
    CONF_CONTEXT_INJECTION_OPTS: {
        CONF_CONTENT_INJECTION_METHOD: CONF_CONTENT_INJECTION_METHOD_TOOL,
    },
    CONF_CHAT_TEMPLATE_OPTS: {
        CONF_CHAT_TEMPLATE_KWARGS: [{"Key": "enable_thinking", "Value": "false"}],
    },
    CONF_REQUEST_BODY_OPTS: RESERVED_REQUEST_BODY,
}

AI_TASK_INPUT = {
    CONF_MODEL: "test-model",
    CONF_AI_TASK_SUPPORTED_ATTRIBUTES: ["generate_data"],
    CONF_TEMPERATURE: 0.5,
    CONF_AI_TASK_TOOLS_SECTION: {
        CONF_LLM_HASS_API: ["assist"],
        CONF_PARALLEL_TOOL_CALLS: CONF_PARALLEL_TOOL_CALLS_DISABLED,
    },
    CONF_CHAT_TEMPLATE_OPTS: {
        CONF_CHAT_TEMPLATE_KWARGS: [{"Key": "enable_thinking", "Value": "false"}],
    },
    CONF_REQUEST_BODY_OPTS: RESERVED_REQUEST_BODY,
}

STORED_SUBENTRY_DATA = {CONF_MODEL: "old-model", CONF_TEMPERATURE: 0.9}

SERVER_ERRORS = pytest.mark.parametrize(
    ("models_error", "weaviate_error", "expected_error"),
    [
        pytest.param(
            OpenAIError("Connection error."),
            None,
            "cannot_connect",
            id="cannot_connect",
        ),
        pytest.param(
            None,
            WeaviateError("Unreachable"),
            "cannot_connect_weaviate",
            id="cannot_connect_weaviate",
        ),
        pytest.param(
            RuntimeError("Unexpected"),
            None,
            "unknown",
            id="unknown",
        ),
    ],
)

SUBENTRY_FLOWS = pytest.mark.parametrize(
    ("handler_cls", "user_input"),
    [
        pytest.param(ConversationFlowHandler, CONVERSATION_INPUT, id="conversation"),
        pytest.param(AITaskDataFlowHandler, AI_TASK_INPUT, id="ai_task_data"),
    ],
)


def _suggested_values(schema: vol.Schema) -> dict[str, Any]:
    """Return the suggested values of a form schema, with sections as dicts."""
    values: dict[str, Any] = {}
    for marker, value in schema.schema.items():
        if isinstance(value, section):
            if nested := _suggested_values(value.schema):
                values[str(marker)] = nested
        elif "suggested_value" in (marker.description or {}):
            values[str(marker)] = marker.description["suggested_value"]
    return values


@pytest.fixture(autouse=True)
def mock_llm_apis() -> Iterator[None]:
    """Offer a single tool provider to the subentry forms."""
    api = MagicMock(id="assist", requires_admin=False)
    api.name = "Assist"
    with patch("homeassistant.helpers.llm.async_get_apis", return_value=[api]):
        yield


@contextmanager
def _failing_server_checks(
    models_error: Exception | None,
    weaviate_error: Exception | None,
) -> Iterator[None]:
    """Make the server checks of the config flow fail with the given errors."""
    client = MagicMock()
    client.models.list = AsyncMock(side_effect=models_error)
    with (
        patch(f"{CONFIG_FLOW}.AsyncOpenAI", return_value=client),
        patch(
            f"{CONFIG_FLOW}.prepare_weaviate_class",
            AsyncMock(side_effect=weaviate_error),
        ),
    ):
        yield


def _server_flow(hass: HomeAssistant) -> LocalAiConfigFlow:
    """Create a server config flow reconfiguring an entry with stored data."""
    flow = LocalAiConfigFlow()
    flow.hass = hass
    flow._async_abort_entries_match = MagicMock()
    flow._get_reconfigure_entry = MagicMock(
        return_value=MagicMock(data=STORED_SERVER_DATA),
    )
    return flow


def _subentry_flow(
    hass: HomeAssistant,
    handler_cls: type[LocalAiSubentryFlowHandler],
    entry_data: dict[str, Any] | None = None,
    stored_data: dict[str, Any] | None = None,
) -> LocalAiSubentryFlowHandler:
    """Create a subentry flow for a server, reconfiguring a stored subentry."""
    entry = MagicMock()
    entry.title = "Test Server"
    entry.data = entry_data or {CONF_SERVER_TYPE: SERVER_TYPE_GENERIC}
    entry.runtime_data.models.list = AsyncMock(return_value=MagicMock(data=[]))
    subentry = MagicMock(data=MappingProxyType(stored_data or STORED_SUBENTRY_DATA))
    handler = handler_cls()
    handler.hass = hass
    handler._get_entry = MagicMock(return_value=entry)
    handler._get_reconfigure_subentry = MagicMock(return_value=subentry)
    return handler


class TestServerFlowKeepsInput:
    """Tests for the server steps showing the form again after an error."""

    @SERVER_ERRORS
    async def test_user_step_keeps_input(
        self,
        hass: HomeAssistant,
        models_error: Exception | None,
        weaviate_error: Exception | None,
        expected_error: str,
    ) -> None:
        """Test the form shows the entered values, sections included."""
        flow = _server_flow(hass)

        with _failing_server_checks(models_error, weaviate_error):
            result = await flow.async_step_user(copy.deepcopy(SERVER_INPUT))

        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {"base": expected_error}
        assert _suggested_values(result["data_schema"]) == SERVER_INPUT

    @SERVER_ERRORS
    async def test_reconfigure_step_keeps_input(
        self,
        hass: HomeAssistant,
        models_error: Exception | None,
        weaviate_error: Exception | None,
        expected_error: str,
    ) -> None:
        """Test the form shows the entered values instead of the stored ones."""
        flow = _server_flow(hass)

        with _failing_server_checks(models_error, weaviate_error):
            result = await flow.async_step_reconfigure(copy.deepcopy(SERVER_INPUT))

        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {"base": expected_error}
        assert _suggested_values(result["data_schema"]) == SERVER_INPUT

    async def test_reconfigure_step_shows_stored_values(
        self,
        hass: HomeAssistant,
    ) -> None:
        """Test the form opens with the stored values."""
        flow = _server_flow(hass)

        result = await flow.async_step_reconfigure()

        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {}
        assert _suggested_values(result["data_schema"]) == STORED_SERVER_DATA


class TestSubentryFlowKeepsInput:
    """Tests for the subentry steps showing the form again after an error."""

    @SUBENTRY_FLOWS
    async def test_user_step_keeps_input(
        self,
        hass: HomeAssistant,
        handler_cls: type[LocalAiSubentryFlowHandler],
        user_input: dict[str, Any],
    ) -> None:
        """Test the form shows the entered values, sections included."""
        handler = _subentry_flow(hass, handler_cls)

        result = await handler.async_step_user(copy.deepcopy(user_input))

        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {"base": REQUEST_BODY_PARAMETER_RESERVED}
        assert result["description_placeholders"] == {"key": "messages"}
        assert _suggested_values(result["data_schema"]) == user_input

    @SUBENTRY_FLOWS
    async def test_reconfigure_step_keeps_input(
        self,
        hass: HomeAssistant,
        handler_cls: type[LocalAiSubentryFlowHandler],
        user_input: dict[str, Any],
    ) -> None:
        """Test the form shows the entered values instead of the stored ones."""
        handler = _subentry_flow(hass, handler_cls)

        result = await handler.async_step_reconfigure(copy.deepcopy(user_input))

        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {"base": REQUEST_BODY_PARAMETER_RESERVED}
        assert _suggested_values(result["data_schema"]) == user_input

    @pytest.mark.parametrize("step", ["user", "reconfigure"])
    async def test_conversation_weaviate_error_keeps_cleared_tools(
        self,
        hass: HomeAssistant,
        step: str,
    ) -> None:
        """Test cleared tool providers stay cleared instead of falling back to the default."""
        user_input = {
            CONF_MODEL: "test-model",
            CONF_LLM_HASS_API: [],
            CONF_WEAVIATE_OPTIONS: {CONF_WEAVIATE_CLASS_NAME: "TestClass"},
        }
        handler = _subentry_flow(
            hass,
            ConversationFlowHandler,
            entry_data={
                CONF_SERVER_TYPE: SERVER_TYPE_GENERIC,
                CONF_WEAVIATE_OPTIONS: {CONF_WEAVIATE_HOST: "http://localhost:8081"},
            },
        )

        with patch(
            f"{CONFIG_FLOW}.prepare_weaviate_class",
            AsyncMock(side_effect=WeaviateError("Unreachable")),
        ):
            step_handler = getattr(handler, f"async_step_{step}")
            result = await step_handler(copy.deepcopy(user_input))

        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {"base": "cannot_connect_weaviate"}
        assert _suggested_values(result["data_schema"]) == user_input

    async def test_conversation_reconfigure_shows_stored_values(
        self,
        hass: HomeAssistant,
    ) -> None:
        """Test the form opens with the stored values, minus removed tool providers."""
        handler = _subentry_flow(
            hass,
            ConversationFlowHandler,
            stored_data={
                CONF_MODEL: "old-model",
                CONF_LLM_HASS_API: ["assist", "removed_api"],
            },
        )

        result = await handler.async_step_reconfigure()

        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {}
        assert _suggested_values(result["data_schema"]) == {
            CONF_MODEL: "old-model",
            CONF_LLM_HASS_API: ["assist"],
        }
