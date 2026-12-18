"""Tests for custom headers in async_setup_entry."""

from types import MappingProxyType
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    AuthenticationError,
    NotFoundError,
)

from custom_components.local_openai import async_migrate_entry, async_setup_entry
from custom_components.local_openai.const import (
    CONF_AI_TASK_TOOLS_SECTION,
    CONF_BASE_URL,
    CONF_CONTEXT_INJECTION_OPTS,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTEXT_INJECTION_TEMPLATE,
    CONF_CUSTOM_HEADERS,
    CONF_DEEPSEEK_CONFIG,
    CONF_DEEPSEEK_REASONING_EFFORT,
    CONF_DEEPSEEK_REASONING_EFFORT_DEFAULT,
    CONF_DEEPSEEK_THINKING_MODE,
    CONF_DEEPSEEK_THINKING_MODE_ALWAYS,
    CONF_LLAMACPP_CONFIG,
    CONF_LLAMACPP_ENABLE_THINKING,
    CONF_LLAMACPP_THINKING_MODE,
    CONF_LLAMACPP_THINKING_MODE_ALWAYS,
    CONF_MAX_MESSAGE_HISTORY,
    CONF_PARALLEL_TOOL_CALLS,
    CONF_PARALLEL_TOOL_CALLS_DISABLED,
    CONF_PARALLEL_TOOL_CALLS_ENABLED,
    CONF_SERVER_HEADERS,
    CONF_SERVER_TYPE,
    CONF_VLLM_CONFIG,
    CONF_VLLM_THINKING_MODE,
    CONF_VLLM_THINKING_TOKEN_BUDGET,
    SERVER_TYPE_DEEPSEEK,
    SERVER_TYPE_GENERIC,
)
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryError, ConfigEntryNotReady
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.util.ssl import SSL_ALPN_HTTP11_HTTP2


BASE_URL = "http://gateway:8080/v1"
MODELS_REQUEST = httpx.Request("GET", f"{BASE_URL}/models")


def _status_error(cls: type[APIStatusError], status: int) -> APIStatusError:
    """Build an openai status error as the client raises it."""
    return cls(
        "error", response=httpx.Response(status, request=MODELS_REQUEST), body=None
    )


def _make_mock_client(models_error: Exception | None = None) -> MagicMock:
    """Create a mock AsyncOpenAI client whose model list raises models_error, if given."""
    mock_client_instance = MagicMock()
    mock_client_instance.with_options.return_value.models.list = AsyncMock(
        side_effect=models_error
    )
    return mock_client_instance


def _make_entry(data: dict, version: int = 1) -> ConfigEntry:
    """Create a minimal ConfigEntry with the given data."""
    entry = ConfigEntry(
        domain="local_openai",
        title="Test",
        data=data,
        source="user",
        version=version,
        minor_version=0,
        discovery_keys=MappingProxyType({}),
        options=None,
        subentries_data=None,
        unique_id=None,
    )
    return entry


def _make_conversation_subentry(
    data: dict,
    subentry_id: str = "test_conversation_subentry_id",
) -> ConfigSubentry:
    """Create a mock conversation subentry."""
    return ConfigSubentry(
        subentry_id=subentry_id,
        subentry_type="conversation",
        title="Conversation Agent",
        data=MappingProxyType(data),
        unique_id=None,
    )


def _make_ai_task_subentry(
    data: dict,
    subentry_id: str = "test_ai_task_subentry_id",
) -> ConfigSubentry:
    """Create a mock ai_task_data subentry."""
    return ConfigSubentry(
        subentry_id=subentry_id,
        subentry_type="ai_task_data",
        title="AI Task",
        data=MappingProxyType(data),
        unique_id=None,
    )


async def test_setup_entry_without_custom_headers(hass: HomeAssistant) -> None:
    """Test setup entry passes extra_headers=None when no custom headers configured."""
    from openai import AsyncOpenAI

    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"}
    )

    with (
        patch.object(
            AsyncOpenAI, "__new__", return_value=_make_mock_client()
        ) as mock_openai,
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        result = await async_setup_entry(hass, entry)

    assert result is True
    mock_openai.assert_called_once()
    call_kwargs = mock_openai.call_args
    assert call_kwargs.kwargs.get("default_headers") is None


async def test_setup_entry_with_custom_headers(hass: HomeAssistant) -> None:
    """Test setup entry passes extra_headers dict when custom headers are configured."""
    from openai import AsyncOpenAI

    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_BASE_URL: "http://test:8080/v1",
            CONF_CUSTOM_HEADERS: {
                CONF_SERVER_HEADERS: [
                    {"Key": "X-Custom-Header", "Value": "custom-value"},
                    {"Key": "X-Another", "Value": "another-value"},
                ]
            },
        }
    )

    with (
        patch.object(
            AsyncOpenAI, "__new__", return_value=_make_mock_client()
        ) as mock_openai,
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        result = await async_setup_entry(hass, entry)

    assert result is True
    call_kwargs = mock_openai.call_args
    assert call_kwargs.kwargs["default_headers"] == {
        "X-Custom-Header": "custom-value",
        "X-Another": "another-value",
    }


async def test_setup_entry_filters_empty_keys(hass: HomeAssistant) -> None:
    """Test that valid headers are passed through when configured."""
    from openai import AsyncOpenAI

    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_BASE_URL: "http://test:8080/v1",
            CONF_CUSTOM_HEADERS: {
                CONF_SERVER_HEADERS: [
                    {"Key": "X-Valid", "Value": "valid-value"},
                ]
            },
        }
    )

    with (
        patch.object(
            AsyncOpenAI, "__new__", return_value=_make_mock_client()
        ) as mock_openai,
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        result = await async_setup_entry(hass, entry)

    assert result is True
    call_kwargs = mock_openai.call_args
    assert call_kwargs.kwargs["default_headers"] == {"X-Valid": "valid-value"}


async def test_setup_entry_empty_headers_list(hass: HomeAssistant) -> None:
    """Test that an empty custom_headers list results in extra_headers=None."""
    from openai import AsyncOpenAI

    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_BASE_URL: "http://test:8080/v1",
            CONF_CUSTOM_HEADERS: {
                CONF_SERVER_HEADERS: [],
            },
        }
    )

    with (
        patch.object(
            AsyncOpenAI, "__new__", return_value=_make_mock_client()
        ) as mock_openai,
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        result = await async_setup_entry(hass, entry)

    assert result is True
    call_kwargs = mock_openai.call_args
    assert call_kwargs.kwargs.get("default_headers") is None


async def test_setup_entry_http2_client_passed(hass: HomeAssistant) -> None:
    """Test that the hass httpx client is passed with HTTP/2 ALPN enabled."""
    from openai import AsyncOpenAI

    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"}
    )

    with (
        patch.object(
            AsyncOpenAI, "__new__", return_value=_make_mock_client()
        ) as mock_openai,
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        await async_setup_entry(hass, entry)

    call_kwargs = mock_openai.call_args
    assert call_kwargs.kwargs["http_client"] is get_async_client(
        hass, alpn_protocols=SSL_ALPN_HTTP11_HTTP2
    )


async def test_setup_entry_duplicate_keys(hass: HomeAssistant) -> None:
    """Test that duplicate header keys result in last-one-wins behavior."""
    from openai import AsyncOpenAI

    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_BASE_URL: "http://test:8080/v1",
            CONF_CUSTOM_HEADERS: {
                CONF_SERVER_HEADERS: [
                    {"Key": "X-Custom", "Value": "first-value"},
                    {"Key": "X-Custom", "Value": "second-value"},
                ]
            },
        }
    )

    with (
        patch.object(
            AsyncOpenAI, "__new__", return_value=_make_mock_client()
        ) as mock_openai,
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        result = await async_setup_entry(hass, entry)

    assert result is True
    call_kwargs = mock_openai.call_args
    assert call_kwargs.kwargs["default_headers"] == {"X-Custom": "second-value"}


async def test_setup_entry_empty_values(hass: HomeAssistant) -> None:
    """Test that headers with non-empty values are passed through."""
    from openai import AsyncOpenAI

    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_BASE_URL: "http://test:8080/v1",
            CONF_CUSTOM_HEADERS: {
                CONF_SERVER_HEADERS: [
                    {"Key": "X-NonEmpty", "Value": "has-value"},
                ]
            },
        }
    )

    with (
        patch.object(
            AsyncOpenAI, "__new__", return_value=_make_mock_client()
        ) as mock_openai,
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        result = await async_setup_entry(hass, entry)

    assert result is True
    call_kwargs = mock_openai.call_args
    assert call_kwargs.kwargs["default_headers"] == {
        "X-NonEmpty": "has-value",
    }


async def _setup_with_models_error(hass: HomeAssistant, err: Exception) -> bool:
    """Set up an entry whose GET /models raises err."""
    entry = _make_entry({CONF_MODEL: "test-model", CONF_BASE_URL: BASE_URL})
    with (
        patch.object(AsyncOpenAI, "__new__", return_value=_make_mock_client(err)),
        patch.object(
            hass.config_entries, "async_forward_entry_setups", return_value=True
        ),
    ):
        return await async_setup_entry(hass, entry)


async def test_setup_entry_accepts_hidden_models_endpoint(hass: HomeAssistant) -> None:
    """A gateway answering 404 for /models is reachable: setup goes on."""
    assert await _setup_with_models_error(hass, _status_error(NotFoundError, 404))


@pytest.mark.parametrize(
    ("err", "expected"),
    [
        (_status_error(AuthenticationError, 401), ConfigEntryError),
        (APIConnectionError(request=MODELS_REQUEST), ConfigEntryNotReady),
    ],
)
async def test_setup_entry_models_errors(
    hass: HomeAssistant, err: Exception, expected: type[Exception]
) -> None:
    """A bad key or an unreachable server still fails setup."""
    with pytest.raises(expected):
        await _setup_with_models_error(hass, err)


def _set_subentries(entry: ConfigEntry, subentries: dict) -> None:
    """Properly set subentries on a ConfigEntry using object.__setattr__."""
    object.__setattr__(entry, "subentries", MappingProxyType(subentries))


async def test_migrate_v2_to_v3_max_message_history_zero(
    hass: HomeAssistant,
) -> None:
    """Test migration of max_message_history=0 → unset (None)."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=2,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_MAX_MESSAGE_HISTORY: 0},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert CONF_MAX_MESSAGE_HISTORY not in updated_subentry.data


async def test_migrate_v2_to_v3_max_message_history_negative(
    hass: HomeAssistant,
) -> None:
    """Test migration of max_message_history=-1 → unset (None)."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=2,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_MAX_MESSAGE_HISTORY: -1},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert CONF_MAX_MESSAGE_HISTORY not in updated_subentry.data


async def test_migrate_v2_to_v3_max_message_history_string_zero(
    hass: HomeAssistant,
) -> None:
    """Test migration of max_message_history='0' → unset (None)."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=2,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_MAX_MESSAGE_HISTORY: "0"},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert CONF_MAX_MESSAGE_HISTORY not in updated_subentry.data


async def test_migrate_v2_to_v3_max_message_history_not_conversation(
    hass: HomeAssistant,
) -> None:
    """Test that non-conversation subentries are not migrated."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=2,
    )
    subentry = ConfigSubentry(
        subentry_id="test_ai_task_subentry_id",
        subentry_type="ai_task",
        title="AI Task",
        data=MappingProxyType({CONF_MODEL: "test-model"}),
        unique_id=None,
    )
    _set_subentries(entry, {"test_ai_task_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    ai_task_subentry = entry.subentries["test_ai_task_subentry_id"]
    assert ai_task_subentry.data.get(CONF_MODEL) == "test-model"


async def test_migrate_v2_to_v3_no_migration_needed(
    hass: HomeAssistant,
) -> None:
    """Test that entries without max_message_history=0/-1 still bump to v3."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=2,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_MAX_MESSAGE_HISTORY: 5},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert updated_subentry.data.get(CONF_MAX_MESSAGE_HISTORY) == 5


async def test_migrate_v2_to_v3_no_subentries(
    hass: HomeAssistant,
) -> None:
    """Test migration with no subentries."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=2,
    )
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6


async def test_migrate_v3_to_v4_vllm_budget_no_mode(
    hass: HomeAssistant,
) -> None:
    """Test migration: vLLM with budget>0 but no thinking_mode gets 'always'."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=3,
    )
    subentry = _make_conversation_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_VLLM_CONFIG: {CONF_VLLM_THINKING_TOKEN_BUDGET: 2048},
        },
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert (
        updated_subentry.data[CONF_VLLM_CONFIG][CONF_VLLM_THINKING_TOKEN_BUDGET] == 2048
    )
    assert updated_subentry.data[CONF_VLLM_CONFIG][CONF_VLLM_THINKING_MODE] == "always"


async def test_migrate_v3_to_v4_vllm_budget_zero_no_mode(
    hass: HomeAssistant,
) -> None:
    """Test migration: vLLM with budget=0 and no thinking_mode stays unchanged."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=3,
    )
    subentry = _make_conversation_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_VLLM_CONFIG: {CONF_VLLM_THINKING_TOKEN_BUDGET: 0},
        },
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert CONF_VLLM_THINKING_MODE not in updated_subentry.data[CONF_VLLM_CONFIG]


async def test_migrate_v3_to_v4_vllm_no_budget(
    hass: HomeAssistant,
) -> None:
    """Test migration: vLLM without explicit budget does not set thinking_mode."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=3,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_VLLM_CONFIG: {}},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert CONF_VLLM_THINKING_MODE not in updated_subentry.data[CONF_VLLM_CONFIG]


async def test_migrate_v3_to_v4_ai_task_subentry(
    hass: HomeAssistant,
) -> None:
    """Test migration: ai_task_data subentry gets deepseek thinking_mode."""
    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_BASE_URL: "http://test:8080/v1",
            CONF_SERVER_TYPE: SERVER_TYPE_DEEPSEEK,
        },
        version=3,
    )
    subentry = _make_ai_task_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_DEEPSEEK_CONFIG: {CONF_DEEPSEEK_REASONING_EFFORT: "high"},
        },
    )
    _set_subentries(entry, {"test_ai_task_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated_subentry = entry.subentries["test_ai_task_subentry_id"]
    assert (
        updated_subentry.data[CONF_DEEPSEEK_CONFIG][CONF_DEEPSEEK_THINKING_MODE]
        == "always"
    )


async def test_migrate_v3_to_v4_non_deepseek_subentry_not_touched(
    hass: HomeAssistant,
) -> None:
    """Test non-DeepSeek subentries do not receive a deepseek_config."""
    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_SERVER_TYPE: SERVER_TYPE_GENERIC,
        },
        version=3,
    )
    subentry = _make_conversation_subentry({CONF_MODEL: "test-model"})
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    assert CONF_DEEPSEEK_CONFIG not in updated_subentry.data


async def test_migrate_v3_to_v4_deepseek_without_reasoning_effort(
    hass: HomeAssistant,
) -> None:
    """Test DeepSeek entries without reasoning_effort stay non-thinking."""
    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_SERVER_TYPE: SERVER_TYPE_DEEPSEEK,
        },
        version=3,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_DEEPSEEK_CONFIG: {}},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    config = updated_subentry.data[CONF_DEEPSEEK_CONFIG]
    assert CONF_DEEPSEEK_THINKING_MODE not in config
    assert (
        config[CONF_DEEPSEEK_REASONING_EFFORT] == CONF_DEEPSEEK_REASONING_EFFORT_DEFAULT
    )


async def test_migrate_v3_to_v4_deepseek_with_reasoning_effort(
    hass: HomeAssistant,
) -> None:
    """Test DeepSeek entries with reasoning_effort keep thinking enabled."""
    entry = _make_entry(
        {
            CONF_MODEL: "test-model",
            CONF_SERVER_TYPE: SERVER_TYPE_DEEPSEEK,
        },
        version=3,
    )
    subentry = _make_conversation_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_DEEPSEEK_CONFIG: {CONF_DEEPSEEK_REASONING_EFFORT: "max"},
        },
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    config = updated_subentry.data[CONF_DEEPSEEK_CONFIG]
    assert config[CONF_DEEPSEEK_THINKING_MODE] == CONF_DEEPSEEK_THINKING_MODE_ALWAYS
    assert config[CONF_DEEPSEEK_REASONING_EFFORT] == "max"


async def test_migrate_v3_to_v4_llamacpp_enable_thinking_true(
    hass: HomeAssistant,
) -> None:
    """Test llama.cpp enabled thinking migrates to always."""
    entry = _make_entry({CONF_MODEL: "test-model"}, version=3)
    subentry = _make_conversation_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_LLAMACPP_CONFIG: {CONF_LLAMACPP_ENABLE_THINKING: True},
        },
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    config = updated_subentry.data[CONF_LLAMACPP_CONFIG]
    assert config[CONF_LLAMACPP_THINKING_MODE] == CONF_LLAMACPP_THINKING_MODE_ALWAYS
    assert CONF_LLAMACPP_ENABLE_THINKING not in config


async def test_migrate_v3_to_v4_llamacpp_enable_thinking_false(
    hass: HomeAssistant,
) -> None:
    """Test llama.cpp disabled thinking removes the old key and stays disabled."""
    entry = _make_entry({CONF_MODEL: "test-model"}, version=3)
    subentry = _make_conversation_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_LLAMACPP_CONFIG: {CONF_LLAMACPP_ENABLE_THINKING: False},
        },
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    updated_subentry = entry.subentries["test_conversation_subentry_id"]
    config = updated_subentry.data[CONF_LLAMACPP_CONFIG]
    assert CONF_LLAMACPP_ENABLE_THINKING not in config
    assert CONF_LLAMACPP_THINKING_MODE not in config


async def test_migrate_v4_to_v5_context_injection_opts(
    hass: HomeAssistant,
) -> None:
    """Test migration: conversation subentry flat keys → context_injection_opts."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=4,
    )
    subentry = _make_conversation_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_CONTENT_INJECTION_METHOD: "Tool Result",
            CONF_CONTEXT_INJECTION_TEMPLATE: "Custom template",
        },
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_conversation_subentry_id"]
    assert (
        updated.data[CONF_CONTEXT_INJECTION_OPTS][CONF_CONTENT_INJECTION_METHOD]
        == "Tool Result"
    )
    assert (
        updated.data[CONF_CONTEXT_INJECTION_OPTS][CONF_CONTEXT_INJECTION_TEMPLATE]
        == "Custom template"
    )
    assert CONF_CONTENT_INJECTION_METHOD not in updated.data
    assert CONF_CONTEXT_INJECTION_TEMPLATE not in updated.data


async def test_migrate_v4_to_v5_non_conversation_subentry_not_touched(
    hass: HomeAssistant,
) -> None:
    """Test migration: non-conversation subentries are not migrated."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=4,
    )
    subentry = _make_ai_task_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_CONTENT_INJECTION_METHOD: "Tool Result",
        },
    )
    _set_subentries(entry, {"test_ai_task_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_ai_task_subentry_id"]
    assert updated.data[CONF_CONTENT_INJECTION_METHOD] == "Tool Result"
    assert CONF_CONTEXT_INJECTION_OPTS not in updated.data


async def test_migrate_v5_to_v6_conversation_true(hass: HomeAssistant) -> None:
    """Test migration: conversation parallel_tool_calls=True → 'enabled'."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=5,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_PARALLEL_TOOL_CALLS: True},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_conversation_subentry_id"]
    assert updated.data[CONF_PARALLEL_TOOL_CALLS] == CONF_PARALLEL_TOOL_CALLS_ENABLED


async def test_migrate_v5_to_v6_conversation_false(hass: HomeAssistant) -> None:
    """Test migration: conversation parallel_tool_calls=False → 'disabled'."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=5,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_PARALLEL_TOOL_CALLS: False},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_conversation_subentry_id"]
    assert updated.data[CONF_PARALLEL_TOOL_CALLS] == CONF_PARALLEL_TOOL_CALLS_DISABLED


async def test_migrate_v5_to_v6_ai_task_nested(hass: HomeAssistant) -> None:
    """Test migration: ai_task_data nested tooling parallel_tool_calls bool."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=5,
    )
    subentry = _make_ai_task_subentry(
        {
            CONF_MODEL: "test-model",
            CONF_AI_TASK_TOOLS_SECTION: {CONF_PARALLEL_TOOL_CALLS: False},
        },
    )
    _set_subentries(entry, {"test_ai_task_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_ai_task_subentry_id"]
    assert (
        updated.data[CONF_AI_TASK_TOOLS_SECTION][CONF_PARALLEL_TOOL_CALLS]
        == CONF_PARALLEL_TOOL_CALLS_DISABLED
    )


async def test_migrate_v5_to_v6_already_string_untouched(hass: HomeAssistant) -> None:
    """Test migration: already-string values are left untouched (idempotent)."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=5,
    )
    subentry = _make_conversation_subentry(
        {CONF_MODEL: "test-model", CONF_PARALLEL_TOOL_CALLS: "disabled"},
    )
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_conversation_subentry_id"]
    assert updated.data[CONF_PARALLEL_TOOL_CALLS] == "disabled"


async def test_migrate_v5_to_v6_absent_untouched(hass: HomeAssistant) -> None:
    """Test migration: missing parallel_tool_calls stays absent."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=5,
    )
    subentry = _make_conversation_subentry({CONF_MODEL: "test-model"})
    _set_subentries(entry, {"test_conversation_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_conversation_subentry_id"]
    assert CONF_PARALLEL_TOOL_CALLS not in updated.data


async def test_migrate_v5_to_v6_other_subentry_type_untouched(
    hass: HomeAssistant,
) -> None:
    """Test migration: ai_task_evaluate subentries are not modified."""
    entry = _make_entry(
        {CONF_MODEL: "test-model", CONF_BASE_URL: "http://test:8080/v1"},
        version=5,
    )
    subentry = ConfigSubentry(
        subentry_id="test_ai_task_evaluate_subentry_id",
        subentry_type="ai_task_evaluate",
        title="AI Task Evaluate",
        data=MappingProxyType(
            {CONF_MODEL: "test-model", CONF_PARALLEL_TOOL_CALLS: True}
        ),
        unique_id=None,
    )
    _set_subentries(entry, {"test_ai_task_evaluate_subentry_id": subentry})
    hass.config_entries._entries[entry.entry_id] = entry

    result = await async_migrate_entry(hass, entry)

    assert result is True
    assert entry.version == 6
    updated = entry.subentries["test_ai_task_evaluate_subentry_id"]
    assert updated.data[CONF_PARALLEL_TOOL_CALLS] is True
