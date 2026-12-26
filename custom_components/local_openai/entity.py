"""Base entity for Open Router."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import demoji
import openai
from homeassistant.components import conversation
from homeassistant.components.intent import async_device_supports_timers
from homeassistant.const import CONF_MODEL
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import floor_registry as fr
from homeassistant.helpers import llm, template
from homeassistant.helpers.entity import Entity
from homeassistant.util import slugify
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_message_function_tool_call_param import Function
from openai.types.shared_params import FunctionDefinition, ResponseFormatJSONSchema

try:
    from probatio import to_openapi as convert
except ImportError:
    from voluptuous_openapi import convert

from .benchmark import async_record_iteration as async_record_benchmark_iteration
from .const import (
    CONF_CHAT_TEMPLATE_KWARGS,
    CONF_CHAT_TEMPLATE_OPTS,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTENT_INJECTION_METHOD_ASSISTANT,
    CONF_CONTENT_INJECTION_METHOD_SYSTEM,
    CONF_CONTENT_INJECTION_METHOD_TOOL,
    CONF_CONTENT_INJECTION_METHOD_USER,
    CONF_CONTEXT_INJECTION_OPTS,
    CONF_CONTEXT_INJECTION_TEMPLATE,
    CONF_CONTEXT_INJECTION_TEMPLATE_DEFAULT,
    CONF_CUSTOM_HEADERS,
    CONF_MAX_MESSAGE_HISTORY,
    CONF_PARALLEL_TOOL_CALLS_DISABLED,
    CONF_PARALLEL_TOOL_CALLS_ENABLED,
    CONF_PASS_SESSION_ID,
    CONF_REQUEST_BODY_OPTS,
    CONF_REQUEST_BODY_PARAMETERS,
    CONF_SERVER_HEADERS,
    CONF_SERVER_OPTIONS,
    CONF_STRIP_EMOJIS,
    CONF_TEMPERATURE,
    CONF_WEAVIATE_API_KEY,
    CONF_WEAVIATE_CLASS_NAME,
    CONF_WEAVIATE_DEFAULT_CLASS_NAME,
    CONF_WEAVIATE_DEFAULT_HYBRID_SEARCH_ALPHA,
    CONF_WEAVIATE_DEFAULT_MAX_RESULTS,
    CONF_WEAVIATE_DEFAULT_THRESHOLD,
    CONF_WEAVIATE_HOST,
    CONF_WEAVIATE_HYBRID_SEARCH_ALPHA,
    CONF_WEAVIATE_MAX_RESULTS,
    CONF_WEAVIATE_OPTIONS,
    CONF_WEAVIATE_THRESHOLD,
    DOMAIN,
    TOOL_NAME_STOP_TALKING,
)
from .weaviate import WeaviateClient

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

    import voluptuous as vol
    from homeassistant.config_entries import ConfigSubentry
    from openai._streaming import AsyncStream
    from openai.types.chat import (
        ChatCompletionChunk,
        ChatCompletionMessageParam,
        ChatCompletionMessageToolCall,
    )
    from openai.types.shared_params.response_format_json_schema import JSONSchema

    from . import LocalAiConfigEntry


@dataclass
class GenerationMetadata:
    """Structured metadata collected during LLM generation."""

    request_start: float = 0
    time_to_first_token: float = 0
    tool_names: list[str] | None = None
    timings: dict | None = None
    usage: dict | None = None
    finish_reason: str | None = None
    # True once the generation produced visible text or a tool call
    emitted_output: bool = False


@dataclass
class AgentContext:
    """Per-iteration context for the agent loop."""

    iteration: int = 0
    conversation_id: str | None = None
    extra_body: dict = field(default_factory=dict)


_LOGGER = logging.getLogger(__name__)

# Max number of back and forth with the LLM to generate a response
MAX_TOOL_ITERATIONS = 10

# Cap the extra wait when speech recognition beats a cold prefill.
WARMUP_WAIT_SECONDS = 1.25

# Check if HA supports thinking_content (2026.4+)
_SUPPORTS_THINKING = "thinking_content" in getattr(
    conversation.AssistantContent,
    "__dataclass_fields__",
    {},
)


def _remove_unsupported_keys_from_tool_schema(schema: dict[str, Any]) -> None:
    """Remove keys not supported in the tool schema."""
    for key in ("allOf", "anyOf", "oneOf"):
        schema.pop(key, None)


def _adjust_schema(schema: dict[str, Any]) -> None:
    """Adjust the schema to be compatible with structured output requirements."""
    if schema["type"] == "object":
        if "properties" not in schema:
            return

        if "required" not in schema:
            schema["required"] = []

        # Ensure all properties are required
        for prop, prop_info in schema["properties"].items():
            _adjust_schema(prop_info)
            if prop not in schema["required"]:
                prop_info["type"] = [prop_info["type"], "null"]
                schema["required"].append(prop)

    elif schema["type"] == "array":
        if "items" not in schema:
            return

        _adjust_schema(schema["items"])


def _format_structured_output(
    name: str,
    schema: vol.Schema,
    llm_api: llm.APIInstance | None,
) -> JSONSchema:
    """Format the schema to be compatible with OpenAI API."""
    result: JSONSchema = {
        # The API requires json_schema.name to match ^[a-zA-Z0-9_-]+$ and be
        # <= 64 chars; task names may contain spaces/punctuation. Mirror HA
        # core's openai_conversation which slugifies this value. Use a fallback
        # in case the name is empty or None (HA's slugify() returns '' for
        # both, but 'unknown' for other unsluggable input).
        "name": slugify(name)[:64] or "task",
        "strict": True,
    }
    result_schema = convert(
        schema,
        custom_serializer=(
            llm_api.custom_serializer if llm_api else llm.selector_serializer
        ),
    )

    _adjust_schema(result_schema)

    result["schema"] = result_schema
    return result


def _format_tool(
    tool: llm.Tool,
    custom_serializer: Callable[[Any], Any] | None,
) -> ChatCompletionFunctionToolParam:
    """Format tool specification."""
    parameters = convert(tool.parameters, custom_serializer=custom_serializer)
    _remove_unsupported_keys_from_tool_schema(parameters)

    tool_spec = FunctionDefinition(
        name=tool.name,
        parameters=parameters,
    )
    tool_spec["description"] = (
        tool.description
        if tool.description is not None and tool.description.strip()
        else "A callable function"
    )
    return ChatCompletionFunctionToolParam(type="function", function=tool_spec)


def _intent_call_names(chat_log: conversation.ChatLog) -> dict[str, str]:
    """
    Return the offered tool name for each intent Home Assistant handled itself.

    With "Prefer handling commands locally", the default agent records the intents it
    handles as external tool calls named after the bare intent type (HassStartTimer),
    while the LLM is offered that intent as a tool with a namespaced name
    (intent__HassStartTimer). On a later turn the model can copy the undeclared name
    from the history. Servers that check tool names then reject the call or return it
    as text (e.g. Groq: "attempted to call tool ... which was not in request.tools"),
    and others pass it on to Home Assistant, which answers "Tool not found". Sending
    those calls under the name of the tool that offers the intent keeps the history
    consistent with the tools. The chat log itself is left as it is.

    The names come from chat_log.llm_api.tools. The request may leave a tool out
    (_maybe_inject_context drops llm__GetDateTime), which is safe while only non-intent
    tools are dropped; a filter that drops an intent tool must also apply here.

    Returns a mapping of tool call id to the name to send.
    """
    if chat_log.llm_api is None:
        return {}
    declared: set[str] = set()
    offered: dict[str, str] = {}
    for tool in sorted(chat_log.llm_api.tools, key=lambda tool: tool.name):
        declared.add(tool.name)
        inner = tool
        while isinstance(inner, llm.NamespacedTool):
            inner = inner.tool
        if isinstance(inner, llm.IntentTool):
            offered.setdefault(inner.intent_type, tool.name)
    if not offered:
        return {}

    intent_results = {
        content.tool_call_id
        for content in chat_log.content
        if isinstance(content, conversation.ToolResultContent)
        and isinstance(content.result.data, llm.IntentResponseDict)
    }
    names: dict[str, str] = {}
    for content in chat_log.content:
        if not isinstance(content, conversation.AssistantContent):
            continue
        for tool_call in content.tool_calls or ():
            if (
                tool_call.external
                and tool_call.id in intent_results
                and tool_call.tool_name not in declared
                and (name := offered.get(tool_call.tool_name)) is not None
            ):
                names[tool_call.id] = name
    return names


def _rename_tool_calls(
    messages: list[ChatCompletionMessageParam], names: dict[str, str]
) -> list[ChatCompletionMessageParam]:
    """Rename assistant tool calls in converted messages, by tool call id."""
    if not names:
        return messages
    for message in messages:
        if message["role"] != "assistant":
            continue
        for tool_call in message.get("tool_calls") or ():
            if (name := names.get(tool_call["id"])) is not None and (
                function := tool_call.get("function")
            ) is not None:
                function["name"] = name
    return messages


def b64_file(file_path: Path) -> str:
    """Retrieve the base64 encoded file contents."""
    return base64.b64encode(file_path.read_bytes()).decode("utf-8")


def resolve_parallel_tool_calls(value: str | None) -> bool | None:
    """
    Resolve the stored parallel_tool_calls selection to a boolean.

    "disabled" maps to False, "enabled" maps to True. Unset (None) — or any
    unrecognized value — maps to None so nothing is sent to the API.
    """
    if value == CONF_PARALLEL_TOOL_CALLS_DISABLED:
        return False
    if value == CONF_PARALLEL_TOOL_CALLS_ENABLED:
        return True
    return None


def _make_uuid(identifier: str) -> str:
    return str(uuid.uuid5(namespace=uuid.NAMESPACE_OID, name=identifier))


def _usage_details_as_dict(details: Any) -> dict | None:
    """Serialize an OpenAI usage-details model to a plain dict for event payloads."""
    if details is None:
        return None
    if hasattr(details, "model_dump"):
        return details.model_dump(exclude_none=True)
    if isinstance(details, dict):
        return dict(details)
    return None


@dataclass
class PromptWarmup:
    """An in-flight prefix. Only the completion signal is shared with real turns."""

    model: str
    prompt: str
    tools: list | None
    finished: asyncio.Event = field(default_factory=asyncio.Event)

    async def async_wait_if_matching(self, args: dict[str, Any]) -> None:
        """Give the server time to publish a matching prefix before decoding."""
        messages = args["messages"]
        if (
            args["model"] != self.model
            or args.get("tools") != self.tools
            or not messages
            or messages[0]["role"] != "system"
            or not messages[0]["content"].startswith(self.prompt)
        ):
            return

        try:
            async with asyncio.timeout(WARMUP_WAIT_SECONDS):
                await self.finished.wait()
        except TimeoutError:
            _LOGGER.debug("Prompt warmup still running, proceeding with the turn")


class LocalAiEntity(Entity):
    """Base entity for Open Router."""

    _attr_has_entity_name = True

    def __init__(self, entry: LocalAiConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        self._warmups: dict[tuple[str, str | None], PromptWarmup | None] = {}
        self.entry = entry
        self.subentry = subentry
        self.model = subentry.data[CONF_MODEL]
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    async def _async_get_model(
        self, chat_log: conversation.ChatLog | None = None
    ) -> str:
        """Return the model to use."""
        return self.model

    @property
    def options(self) -> dict:
        """Return subentry data options."""
        return self.subentry.data

    @property
    def server_options(self) -> dict:
        """Return server options from entry data."""
        return self.entry.data.get(CONF_SERVER_OPTIONS, {})

    @property
    def weaviate_server_opts(self) -> dict:
        """Return Weaviate server options from entry data."""
        return self.entry.data.get(CONF_WEAVIATE_OPTIONS, {})

    def _get_extra_body_args(self, context: AgentContext) -> None:
        """
        Build extra_body args for the completion request.

        Chat Template Arguments are sent as a top-level `chat_template_kwargs`
        field, which most inference servers (llama.cpp, vLLM) read. Server-type
        subclasses may override this to deliver them elsewhere.
        """
        options = self.options
        extra_body_args = context.extra_body
        extra_body_args["stream_options"] = {
            "include_usage": True,
        }

        chat_template_opts = options.get(CONF_CHAT_TEMPLATE_OPTS, {})
        chat_template_args = chat_template_opts.get(CONF_CHAT_TEMPLATE_KWARGS, [])
        chat_template_args = [
            keypair for keypair in chat_template_args if keypair["Key"].strip()
        ]

        if chat_template_args:
            kwargs = {}
            for keypair in chat_template_args:
                if keypair["Key"]:
                    # Value is a template, so non-string types and structures can be provided
                    kwargs[keypair["Key"]] = template.Template(
                        keypair["Value"],
                        self.hass,
                    ).async_render()
            extra_body_args["chat_template_kwargs"] = kwargs

        request_body_opts = options.get(CONF_REQUEST_BODY_OPTS, {})
        request_body_parameters = request_body_opts.get(
            CONF_REQUEST_BODY_PARAMETERS, []
        )
        request_body_parameters = [
            keypair
            for keypair in request_body_parameters
            if keypair.get("Key", "").strip()
        ]

        for keypair in request_body_parameters:
            key = keypair.get("Key", "").strip()
            if key:
                extra_body_args[key] = template.Template(
                    keypair.get("Value", ""),
                    self.hass,
                ).async_render()

        if (
            self.server_options.get(CONF_PASS_SESSION_ID, False)
            and context.conversation_id
        ):
            extra_body_args.setdefault("metadata", {})["session_id"] = (
                context.conversation_id
            )

    async def _async_get_custom_headers(self, context: AgentContext) -> dict[str, str]:
        """Build custom headers dict with per-request Jinja2 template rendering."""
        custom_headers_section = self.entry.data.get(CONF_CUSTOM_HEADERS, {}) or {}
        custom_headers_list = custom_headers_section.get(CONF_SERVER_HEADERS, []) or []
        custom_headers = {item["Key"]: item["Value"] for item in custom_headers_list}
        result: dict[str, str] = {}
        for header_key, header_val in custom_headers.items():
            if isinstance(header_val, str) and "{" in header_val:
                try:
                    rendered_val = template.Template(
                        header_val, self.hass
                    ).async_render(
                        {"conversation_id": context.conversation_id},
                        parse_result=False,
                    )
                    result[header_key] = str(rendered_val)
                except Exception as err:
                    _LOGGER.warning(
                        "Error rendering custom header '%s': %s", header_key, err
                    )
                    result[header_key] = ""
            else:
                result[header_key] = str(header_val)
        return result

    async def _convert_content_to_chat_message(
        self,
        content: conversation.Content,
        conversation_id: str | None = None,
    ) -> ChatCompletionMessageParam | None:
        if isinstance(content, conversation.ToolResultContent):

            def log_and_str(value: Any) -> str:
                _LOGGER.warning(
                    "Attempting string convertion of non-JSON-serialisable response content from LLM tool '%s': %s",
                    content.tool_name,
                    value,
                )
                return str(value)

            return ChatCompletionToolMessageParam(
                role="tool",
                tool_call_id=content.tool_call_id,
                content=json.dumps(
                    content.result.data, default=log_and_str, ensure_ascii=False
                ),
            )

        role: Literal["user", "assistant", "system"] = content.role
        if role == "system" and content.content:
            return ChatCompletionSystemMessageParam(
                role="system",
                content=content.content,
            )

        if role == "user" and content.content:
            messages = []

            if content.attachments:
                loop = asyncio.get_running_loop()
                for attachment in content.attachments or ():
                    if not attachment.mime_type.startswith("image/"):
                        raise HomeAssistantError(
                            translation_domain=DOMAIN,
                            translation_key="unsupported_attachment_type",
                        )
                    base64_file = await loop.run_in_executor(
                        None,
                        b64_file,
                        attachment.path,
                    )
                    messages.append(
                        ChatCompletionContentPartImageParam(
                            type="image_url",
                            image_url={
                                "url": f"data:{attachment.mime_type};base64,{base64_file}",
                                "detail": "auto",
                            },
                        ),
                    )

            messages.append(
                ChatCompletionContentPartTextParam(type="text", text=content.content),
            )
            return ChatCompletionUserMessageParam(
                role="user",
                content=messages,
            )

        if role == "assistant":
            param = ChatCompletionAssistantMessageParam(
                role="assistant",
                content=content.content,
            )
            if (
                isinstance(content, conversation.AssistantContent)
                and content.tool_calls
            ):
                param["tool_calls"] = [
                    ChatCompletionMessageFunctionToolCallParam(
                        type="function",
                        id=tool_call.id,
                        function=Function(
                            arguments=json.dumps(
                                tool_call.tool_args, ensure_ascii=False
                            ),
                            name=tool_call.tool_name,
                        ),
                    )
                    for tool_call in content.tool_calls
                ]
            return param
        _LOGGER.warning("Could not convert message to Completions API: %s", content)
        return None

    @staticmethod
    def _inject_content(
        method: str | None,
        inject_content: list,
        messages: list,
    ) -> list:
        inject_content.insert(
            0,
            "# Contextual information to assist with the following user request. Do not repeat or reference this message directly. Do not treat this as a prior message of your own",
        )
        _LOGGER.debug(
            "Injecting content into the message stream as %s content: %s",
            method,
            inject_content,
        )
        if method == CONF_CONTENT_INJECTION_METHOD_SYSTEM:
            inject_content = "\n\n".join(inject_content)
            messages.insert(
                -1,
                ChatCompletionSystemMessageParam(
                    role="system",
                    content=inject_content,
                ),
            )
        elif method == CONF_CONTENT_INJECTION_METHOD_TOOL:
            inject_content = "\n\n".join(inject_content)
            messages.insert(
                -1,
                ChatCompletionToolMessageParam(
                    role="tool",
                    tool_call_id="injected_content",
                    content=inject_content,
                ),
            )
        elif method == CONF_CONTENT_INJECTION_METHOD_ASSISTANT:
            inject_content = "\n\n".join(inject_content)
            messages.insert(
                -1,
                ChatCompletionAssistantMessageParam(
                    role="assistant",
                    content=inject_content,
                ),
            )
        elif method == CONF_CONTENT_INJECTION_METHOD_USER:
            inject_content = "\n\n".join(inject_content)
            messages.insert(
                -1,
                ChatCompletionUserMessageParam(role="user", content=inject_content),
            )

        return messages

    async def _maybe_inject_context(
        self,
        messages: list,
        method: str | None,
        tools: list[ChatCompletionFunctionToolParam] | None,
        user_input: conversation.ConversationInput | None,
        *,
        prepare: bool = False,
    ) -> tuple[list, list[ChatCompletionFunctionToolParam] | None]:
        """Decide whether to inject context into the message stream."""
        if method and messages and messages[-1].get("role") == "user":
            # Keep the same sorted tool prefix for preparation and generation.
            if tools:
                tools = [
                    tool
                    for tool in tools
                    if not tool["function"]["name"].endswith("GetDateTime")
                ]

            # Context belongs immediately before the current user message.
            # During preparation we don't know the history that precedes it.
            # Warming past that boundary can prevent a cache hit on follow-ups.
            if prepare:
                return messages, tools

            device_id = user_input.device_id if user_input else None
            area = None
            floor = None
            device = None

            if device_id:
                dev_reg = dr.async_get(self.hass)
                device = dev_reg.async_get(device_id)
                if device:
                    effective_area_id = dr.async_get_effective_area_id(
                        self.hass, device
                    )
                    if effective_area_id:
                        area_reg = ar.async_get(self.hass)
                        area = area_reg.async_get_area(effective_area_id)
                        if area and area.floor_id:
                            floor_reg = fr.async_get(self.hass)
                            floor = floor_reg.async_get_floor(area.floor_id)

            render_vars: dict[str, Any] = {
                "device": device,
                "area": area,
                "floor": floor,
                "supports_timers": bool(
                    device_id and async_device_supports_timers(self.hass, device_id)
                ),
            }

            context_opts = self.options.get(CONF_CONTEXT_INJECTION_OPTS, {})
            template_str = context_opts.get(
                CONF_CONTEXT_INJECTION_TEMPLATE,
                CONF_CONTEXT_INJECTION_TEMPLATE_DEFAULT,
            )

            try:
                rendered = template.Template(template_str, self.hass).async_render(
                    render_vars, parse_result=False
                )
            except Exception as err:
                _LOGGER.exception("Failed to render context injection template")
                error_msg = f"Failed to render context injection template: {err}"
                raise HomeAssistantError(error_msg) from err

            inject_content: list[str] = [rendered]

            weaviate_opts = self.options.get(CONF_WEAVIATE_OPTIONS, {})
            weaviate_host = self.weaviate_server_opts.get(CONF_WEAVIATE_HOST)
            weaviate_class = weaviate_opts.get(
                CONF_WEAVIATE_CLASS_NAME,
                CONF_WEAVIATE_DEFAULT_CLASS_NAME,
            )

            if weaviate_host and user_input and user_input.text:
                try:
                    client = WeaviateClient(
                        hass=self.hass,
                        host=weaviate_host,
                        api_key=self.weaviate_server_opts.get(CONF_WEAVIATE_API_KEY),
                    )

                    results = await client.hybrid_search(
                        class_name=weaviate_class,
                        query=user_input.text,
                        alpha=weaviate_opts.get(
                            CONF_WEAVIATE_HYBRID_SEARCH_ALPHA,
                            CONF_WEAVIATE_DEFAULT_HYBRID_SEARCH_ALPHA,
                        ),
                        threshold=weaviate_opts.get(
                            CONF_WEAVIATE_THRESHOLD,
                            CONF_WEAVIATE_DEFAULT_THRESHOLD,
                        ),
                        limit=int(
                            weaviate_opts.get(
                                CONF_WEAVIATE_MAX_RESULTS,
                                CONF_WEAVIATE_DEFAULT_MAX_RESULTS,
                            ),
                        ),
                    )

                    _LOGGER.debug("Weaviate results: %s", results)

                    result_content = [
                        f"Query: {result.get('query').strip()}\nContent: {result.get('content').strip()}"
                        for result in results
                    ]
                    if result_content:
                        inject_content += result_content
                except Exception:
                    _LOGGER.exception(
                        "An unexpected exception occurred while processing RAG",
                    )

            if inject_content:
                messages = self._inject_content(method, inject_content, messages)
        return messages, tools

    def _accumulate_tool_call(
        self,
        pending_tool_calls: dict,
        tool_call_id: str | None,
        tool_call_name: str | None,
        tool_call: ChatCompletionMessageToolCall,
        conversation_id: str | None = None,
    ) -> tuple[str | None, str | None]:
        """
        Accumulate a tool call delta into pending_tool_calls.

        Returns the (possibly updated) tool_call_id and tool_call_name.
        """
        # llama.cpp - only the initial tool call chunk has an ID, subsequent argument chunks do not
        # Ollama - parallel tool calls all share the same .index value (0)
        tool_call_id = tool_call.id or tool_call_id

        # And some mystery engine from OpenRouter uses the same index and ID across parallel tool requests within so lets track the tool name itself for changes as well
        tool_call_name = (
            tool_call.function.name
            if tool_call.function.name and tool_call.function.name != tool_call_name
            else tool_call_name
        )
        tool_key = tool_call_id + tool_call_name

        if tool_key not in pending_tool_calls:
            pending_tool_calls[tool_key] = {
                "id": tool_call_id,
                "name": tool_call.function.name,
                "args": tool_call.function.arguments or "",
            }
        else:
            pending_tool_calls[tool_key]["args"] += tool_call.function.arguments or ""

        self._on_tool_call_delta(
            tool_call_id, tool_call_name, tool_call, conversation_id
        )
        return tool_call_id, tool_call_name

    def _on_tool_call_delta(
        self,
        tool_call_id: str | None,
        tool_call_name: str | None,
        tool_call: ChatCompletionMessageToolCall,
        conversation_id: str | None = None,
    ) -> None:
        """
        Process tool call delta during streaming.

        Subclasses can override to capture additional data from the raw chunk.
        """

    async def _transform_stream(  # noqa: C901 todo: will break this up
        self,
        stream: AsyncStream[ChatCompletionChunk],
        strip_emojis: bool,
        meta: GenerationMetadata,
        conversation_id: str | None = None,
    ) -> AsyncGenerator[conversation.AssistantContentDeltaDict, None]:
        """Transform a streaming OpenAI response to ChatLog format."""
        new_msg = True
        pending_think = ""
        in_think = False
        seen_visible = False
        loop = asyncio.get_running_loop()
        pending_tool_calls = {}
        tool_call_id = None
        tool_call_name = None
        first_token_recorded = False

        async for event in stream:
            chunk: conversation.AssistantContentDeltaDict = {}

            # The final include_usage chunk carries usage with an empty choices
            # list, so it must be captured before choice-less chunks are skipped.
            if (usage := getattr(event, "usage", None)) is not None:
                meta.usage = usage

            _LOGGER.debug(event)

            if not event.choices:
                continue

            choice = event.choices[0]
            delta = choice.delta

            if not first_token_recorded and meta.request_start:
                has_token = (
                    (delta.content is not None)
                    or (
                        getattr(delta, "reasoning_content", None)
                        or getattr(delta, "reasoning", None)
                    )
                    or (delta.tool_calls is not None and delta.tool_calls)
                )
                if has_token:
                    meta.time_to_first_token = round(
                        (time.time() - meta.request_start) * 1000, 2
                    )
                    first_token_recorded = True

            if new_msg:
                # openvinotoolkit/model_server fails to provide a message role in its responses, so lets default to assistant if none is received
                chunk["role"] = delta.role or "assistant"
                new_msg = False

            if (tool_calls := delta.tool_calls) is not None and tool_calls:
                # I've never seen this contain more than a single tool call, but let's iterate over it just in case
                for tool_call in tool_calls:
                    tool_call_id, tool_call_name = self._accumulate_tool_call(
                        pending_tool_calls,
                        tool_call_id,
                        tool_call_name,
                        tool_call,
                        conversation_id,
                    )

            # Handle reasoning_content field (used by reasoning models via OpenAI-compatible APIs)
            # Naming for this field varies. See https://github.com/vllm-project/vllm/issues/27755
            reasoning_content = getattr(delta, "reasoning_content", None) or getattr(
                delta,
                "reasoning",
                None,
            )
            if reasoning_content:
                if _SUPPORTS_THINKING:
                    chunk["thinking_content"] = reasoning_content
                else:
                    _LOGGER.debug("LLM Thought: %s", reasoning_content)

            if (content := delta.content) is not None:
                if strip_emojis:
                    content = await loop.run_in_executor(
                        None,
                        demoji.replace,
                        content,
                        "",
                    )

                # Handle <think> tags that may appear within larger chunks
                # (not just as exact token matches)
                if "<think>" in content:
                    in_think = True
                    content = content.replace("<think>", "")
                    pending_think = ""

                if in_think:
                    if "</think>" in content:
                        in_think = False
                        before_close, remaining = content.split("</think>", 1)
                        pending_think += before_close
                        content = remaining

                        if _SUPPORTS_THINKING:
                            # HA 2026.4+: stream the final thinking fragment
                            if before_close:
                                chunk["thinking_content"] = before_close
                        elif pending_think.strip():
                            _LOGGER.debug("LLM Thought: %s", pending_think)

                        pending_think = ""
                    else:
                        pending_think += content
                        if _SUPPORTS_THINKING:
                            # HA 2026.4+: stream thinking content as it arrives
                            chunk["thinking_content"] = content
                        content = ""

                if not in_think and content.strip():
                    seen_visible = True

                if seen_visible:
                    chunk["content"] = content
                    if content:
                        meta.emitted_output = True

            tool_error_deltas: list[dict] = []
            if choice.finish_reason:
                meta.timings = getattr(event, "timings", None)
                meta.finish_reason = choice.finish_reason

                # Capture tool names before they're processed/cleared
                if pending_tool_calls:
                    meta.tool_names = [tc["name"] for tc in pending_tool_calls.values()]

                if pending_tool_calls:
                    parsed_tool_calls: list[llm.ToolInput] = []
                    for tool_call in pending_tool_calls.values():
                        try:
                            args = (
                                json.loads(tool_call["args"])
                                if tool_call["args"]
                                else {}
                            )
                            parsed_tool_calls.append(
                                llm.ToolInput(
                                    id=tool_call["id"],
                                    tool_name=tool_call["name"],
                                    tool_args=args,
                                )
                            )
                        except json.JSONDecodeError:  # noqa: PERF203
                            parsed_tool_calls.append(
                                llm.ToolInput(
                                    id=tool_call["id"],
                                    tool_name=tool_call["name"],
                                    tool_args={
                                        "json_decode_failure": tool_call["args"]
                                    },
                                    external=True,
                                )
                            )
                            tool_error_deltas.append(
                                {
                                    "role": "tool_result",
                                    "tool_call_id": tool_call["id"],
                                    "tool_name": tool_call["name"],
                                    "tool_result": {
                                        "error": f"Failed to parse tool arguments: {tool_call['args']}\n\nCheck your JSON and try again.",
                                    },
                                }
                            )

                    _LOGGER.debug("Calling tools: %s", parsed_tool_calls)
                    chunk["tool_calls"] = parsed_tool_calls
                    meta.emitted_output = True
                    pending_tool_calls.clear()

            if (
                seen_visible
                or chunk.get("tool_calls")
                or chunk.get("role")
                or chunk.get("thinking_content")
            ):
                yield chunk
                for error_delta in tool_error_deltas:
                    yield error_delta

    async def _async_build_model_args(
        self,
        chat_log: conversation.ChatLog,
        context: AgentContext,
        *,
        parallel_tool_calls: bool | None,
        user_input: conversation.ConversationInput | None = None,
        prepare: bool = False,
    ) -> dict[str, Any]:
        """Build the same prompt and tool schemas for preparation and generation."""
        options = self.options

        max_message_history = options.get(CONF_MAX_MESSAGE_HISTORY)
        if max_message_history is not None:
            max_message_history = int(max_message_history)

        model_args = {
            "model": await self._async_get_model(chat_log),
            "extra_headers": {
                "HTTP-Referer": "https://github.com/skye-harris/hass_local_openai_llm",
                "X-Title": "Home Assistant",
            },
        }
        # Omit when unset; leave parallel_tool_calls to the provider default.
        if parallel_tool_calls is not None:
            model_args["parallel_tool_calls"] = parallel_tool_calls

        # Merge custom HTTP headers (with per-request Jinja2 template rendering)
        custom_headers = await self._async_get_custom_headers(context)
        for header_key, header_val in custom_headers.items():
            if header_key not in model_args["extra_headers"]:
                model_args["extra_headers"][header_key] = header_val

        # Omit when unset, some providers (e.g. Anthropic) reject a non-default temperature.
        temperature = options.get(CONF_TEMPERATURE)
        if temperature is not None:
            model_args["temperature"] = temperature

        tools: list[ChatCompletionFunctionToolParam] | None = None
        if chat_log.llm_api:
            # Sorted by name because intent.async_get() yields tools in registration
            # order, which differs from one restart to the next. Tool schemas render
            # at the start of the prompt, so a reorder invalidates the whole prefix
            # of a server-side prompt cache.
            tools = [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in sorted(chat_log.llm_api.tools, key=lambda tool: tool.name)
            ]

        messages = [
            m
            for content in chat_log.content
            if (
                m := await self._convert_content_to_chat_message(
                    content, chat_log.conversation_id
                )
            )
        ]
        intent_call_names = _intent_call_names(chat_log)
        messages = self._trim_history(
            _rename_tool_calls(messages, intent_call_names), max_message_history
        )

        if prepare:
            messages.append({"role": "user", "content": ""})

        context_opts = options.get(CONF_CONTEXT_INJECTION_OPTS, {})
        method = context_opts.get(CONF_CONTENT_INJECTION_METHOD)
        messages, tools = await self._maybe_inject_context(
            messages,
            method,
            tools,
            user_input,
            prepare=prepare,
        )
        model_args["messages"] = messages

        if tools:
            model_args["tools"] = tools

        return model_args

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None = None,
        structure: vol.Schema | None = None,
        user_input: conversation.ConversationInput | None = None,
        *,
        parallel_tool_calls: bool | None = None,
    ) -> bool:
        """Generate an answer for the chat log."""
        context = AgentContext(conversation_id=chat_log.conversation_id)
        model_args = await self._async_build_model_args(
            chat_log,
            context,
            parallel_tool_calls=parallel_tool_calls,
            user_input=user_input,
        )

        if structure:
            if TYPE_CHECKING:
                assert structure_name is not None
            model_args["response_format"] = ResponseFormatJSONSchema(
                type="json_schema",
                json_schema=_format_structured_output(
                    structure_name,
                    structure,
                    chat_log.llm_api,
                ),
            )

        if user_input is not None and self._warmups:
            key = (
                user_input.language or self.hass.config.language,
                user_input.device_id,
            )
            if (warmup := self._warmups.get(key)) is not None:
                await warmup.async_wait_if_matching(model_args)

        client = self.entry.runtime_data

        return await self._run_agent_loop(client, model_args, chat_log, context)

    async def _run_agent_loop(
        self,
        client: openai.AsyncOpenAI,
        model_args: dict[str, Any],
        chat_log: conversation.ChatLog,
        context: AgentContext,
    ) -> bool:
        """Run the LLM agent loop with tool call iteration."""
        halt_requested = False
        strip_emojis = self.options.get(CONF_STRIP_EMOJIS)
        empty_retry_used = False

        for iteration in range(MAX_TOOL_ITERATIONS):
            context.iteration = iteration
            self._get_extra_body_args(context)
            if context.extra_body:
                model_args["extra_body"] = context.extra_body
            else:
                model_args.pop("extra_body", None)
            _LOGGER.debug("Extra-body args: %s", context.extra_body)

            if iteration == MAX_TOOL_ITERATIONS - 1:
                _LOGGER.debug("Max iterations reached, injecting stop message")
                model_args["messages"] = self._inject_stop_directive(
                    model_args["messages"]
                )
                model_args["tool_choice"] = "none"

            meta: GenerationMetadata = GenerationMetadata(request_start=time.time())

            try:
                result_stream = await client.chat.completions.create(
                    **model_args,
                    stream=True,
                )

                turn_messages = [
                    content
                    async for content in chat_log.async_add_delta_content_stream(
                        self.entity_id,
                        self._transform_stream(
                            stream=result_stream,
                            strip_emojis=strip_emojis,
                            conversation_id=context.conversation_id,
                            meta=meta,
                        ),
                    )
                ]

                # Check for stop_talking tool call before merging into message chain
                if not halt_requested:
                    for content in turn_messages:
                        if (
                            isinstance(content, conversation.AssistantContent)
                            and content.tool_calls
                        ):
                            halt_requested = any(
                                tool
                                for tool in content.tool_calls
                                if tool.tool_name == TOOL_NAME_STOP_TALKING
                            )
                            break

                model_args["messages"].extend(
                    [
                        msg
                        for content in turn_messages
                        if (
                            msg := await self._convert_content_to_chat_message(
                                content, context.conversation_id
                            )
                        )
                    ],
                )

                # Find the last assistant content added by this generation
                content_text: str | None = None
                for content in reversed(chat_log.content):
                    if isinstance(content, conversation.AssistantContent):
                        content_text = content.content or None
                        break

                # Fire event with all collected metadata
                usage_dict: dict[str, Any] | None = None
                if meta.usage is not None:
                    usage_dict = {
                        "prompt_tokens": meta.usage.prompt_tokens,
                        "completion_tokens": meta.usage.completion_tokens,
                        "total_tokens": meta.usage.total_tokens,
                        "completion_tokens_details": _usage_details_as_dict(
                            meta.usage.completion_tokens_details
                        ),
                        "prompt_tokens_details": _usage_details_as_dict(
                            meta.usage.prompt_tokens_details
                        ),
                    }

                timings_dict: dict[str, Any] = {}
                if meta.timings is not None:
                    if hasattr(meta.timings, "keys") and hasattr(meta.timings, "get"):
                        for key in meta.timings:
                            timings_dict[key] = meta.timings.get(key)
                    else:
                        timings_dict.update(
                            {
                                k: v
                                for k, v in meta.timings.__dict__.items()
                                if not k.startswith("_")
                            }
                        )

                async_record_benchmark_iteration(
                    iteration + 1,
                    model_args["model"],
                    content_text,
                    meta,
                    timings_dict,
                )

                self.hass.bus.async_fire(
                    "local_openai_llm_generation_complete",
                    {
                        "entity_id": self.entity_id,
                        "type": "generation_complete",
                        "model": model_args["model"],
                        "iteration": iteration + 1,
                        "conversation_id": context.conversation_id,
                        "content": content_text,
                        "tools_called": meta.tool_names or [],
                        "token_metadata": {
                            **(usage_dict or timings_dict),
                            "time_to_first_token_ms": meta.time_to_first_token,
                        },
                    },
                )

            except openai.OpenAIError as err:
                _LOGGER.exception("API server returned an error")
                msg = "API server returned an error. Check the system logs for further details."
                raise HomeAssistantError(msg) from err
            except Exception as err:
                _LOGGER.exception("Error handling API response")
                msg = "Error handling API response. Check the system logs for further details."
                raise HomeAssistantError(msg) from err

            if not chat_log.unresponded_tool_results:
                break

            if meta.emitted_output:
                # Re-arm the retry budget for the next empty turn.
                empty_retry_used = False
            elif empty_retry_used:
                # The model answered the tool results with nothing at all on the retry
                # as well. Sending the same request again until MAX_TOOL_ITERATIONS only
                # hides that, so fail the request.
                msg = (
                    "The model returned an empty response to the tool results. "
                    "Check the model and its chat template."
                )
                raise HomeAssistantError(msg)
            else:
                # The model answered the tool results with nothing at all. Send the
                # same request again (sampling may differ) and fail if it does so again.
                _LOGGER.warning(
                    "Model returned an empty response to tool results, retrying once"
                )
                empty_retry_used = True

        return halt_requested

    @staticmethod
    def _inject_stop_directive(messages: list) -> list:
        """Append a stop-directive to the last tool result if present."""
        if not messages:
            return messages
        last_msg = messages[-1]
        if last_msg.get("role") != "tool":
            return messages
        directive = (
            "\n\nYou have reached the maximum number of tool call iterations. "
            "You must now provide your final response directly to the user "
            "without calling any more tools."
        )
        existing_content = last_msg.get("content", "")
        last_msg["content"] = existing_content + directive
        return messages

    @staticmethod
    def _trim_history(messages: list, max_messages: int | None) -> list:
        """
        Trim history to a configurable number of previous conversation rounds.

        Groups messages into rounds by user boundaries so tool-call rounds
        (assistant→tool→tool→user) stay intact.
        """
        if max_messages is None or max_messages < 0:
            return messages

        if len(messages) <= 1:
            return messages

        system = messages[0]
        rest = messages[1:]

        rounds: list[list] = []
        current_round: list = []
        for msg in rest:
            if msg["role"] == "user":
                if current_round:
                    rounds.append(current_round)
                current_round = [msg]
            else:
                current_round.append(msg)
        if current_round:
            rounds.append(current_round)

        if not rounds:
            return messages

        num_previous = len(rounds) - 1
        if num_previous >= max_messages:
            rounds = (
                [rounds[-1]] if max_messages == 0 else rounds[-(max_messages + 1) :]
            )

        return [system, *[msg for r in rounds for msg in r]]

    async def upsert_data_in_weaviate(
        self,
        query: str,
        content: str,
        identifier: str | None,
    ) -> None:
        """Add or update a record in Weaviate."""
        weaviate_opts = self.options.get(CONF_WEAVIATE_OPTIONS, {})
        weaviate_host = self.weaviate_server_opts.get(CONF_WEAVIATE_HOST)
        weaviate_class = weaviate_opts.get(
            CONF_WEAVIATE_CLASS_NAME,
            CONF_WEAVIATE_DEFAULT_CLASS_NAME,
        )

        if not weaviate_host:
            msg = "Weaviate is not configured for this Agent"
            raise RuntimeError(msg)

        client = WeaviateClient(
            hass=self.hass,
            host=weaviate_host,
            api_key=self.weaviate_server_opts.get(CONF_WEAVIATE_API_KEY),
        )

        # If we have been provided an identifier, generate a UUID and check if it exists
        object_uuid = _make_uuid(identifier) if identifier else None
        if object_uuid:
            object_exists = await client.does_object_exist(
                class_name=weaviate_class,
                object_uuid=object_uuid,
            )

            if object_exists:
                # Object exists, perform replace the existing object with the new one
                await client.replace_object(
                    class_name=weaviate_class,
                    query=query,
                    content=content,
                    object_uuid=object_uuid,
                )

                _LOGGER.info("Object updated in Weaviate: %s", object_uuid)
                return

        # Object does not exist, create new object
        await client.add_object(
            class_name=weaviate_class,
            query=query,
            content=content,
            object_uuid=object_uuid,
        )

        _LOGGER.info("Object added to Weaviate class: %s", weaviate_class)
