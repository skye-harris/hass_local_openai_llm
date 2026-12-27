"""Conversation support for Local OpenAI LLM."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from homeassistant.components import conversation
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT, MATCH_ALL
from homeassistant.core import Context
from homeassistant.helpers import llm

from .benchmark import async_get_prompt as async_get_benchmark_prompt
from .benchmark import async_wrap_tools as async_wrap_benchmark_tools
from .const import (
    CONF_ALWAYS_CONTINUE_CONVERSATION,
    CONF_ALWAYS_CONTINUE_CONVERSATION_DEFAULT,
    CONF_PARALLEL_TOOL_CALLS,
    CONF_PROMPT_WARMUP,
    CONF_PROMPT_WARMUP_DEVICE,
    CONF_SERVER_TYPE,
    DOMAIN,
    LOGGER,
    SERVER_TYPE_DEEPSEEK,
    SERVER_TYPE_GENERIC,
    SERVER_TYPE_GOOGLE_GEMINI,
    SERVER_TYPE_LLAMACPP,
    SERVER_TYPE_LOCALAI,
    SERVER_TYPE_VLLM,
    TOOL_NAME_STOP_TALKING,
)
from .entity import (
    AgentContext,
    LocalAiEntity,
    PromptWarmup,
    resolve_parallel_tool_calls,
)
from .tools.api import InternalToolApi
from .tools.stop_talking import StopTalkingTool

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import LocalAiConfigEntry


WARMUP_TIMEOUT_SECONDS = 4


def _get_conversation_entity(
    server_type: str,
) -> type[LocalAiConversationEntity]:
    if getattr(_get_conversation_entity, "entity_map", None) is None:
        from .entities.deepseek import DeepSeekConversationEntity  # noqa: PLC0415
        from .entities.google_gemini import (  # noqa: PLC0415
            GoogleGeminiConversationEntity,
        )
        from .entities.llama_cpp import LlamaCppConversationEntity  # noqa: PLC0415
        from .entities.localai import LocalAIServerConversationEntity  # noqa: PLC0415
        from .entities.vllm import VllmConversationEntity  # noqa: PLC0415

        _get_conversation_entity.entity_map = {
            SERVER_TYPE_DEEPSEEK: DeepSeekConversationEntity,
            SERVER_TYPE_GOOGLE_GEMINI: GoogleGeminiConversationEntity,
            SERVER_TYPE_LLAMACPP: LlamaCppConversationEntity,
            SERVER_TYPE_LOCALAI: LocalAIServerConversationEntity,
            SERVER_TYPE_VLLM: VllmConversationEntity,
        }

    return _get_conversation_entity.entity_map.get(
        server_type,
        LocalAiConversationEntity,
    )


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: LocalAiConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up conversation entities."""
    entity_cls = _get_conversation_entity(
        config_entry.data.get(CONF_SERVER_TYPE, SERVER_TYPE_GENERIC),
    )
    for subentry_id, subentry in config_entry.subentries.items():
        if subentry.subentry_type != "conversation":
            continue
        async_add_entities(
            [entity_cls(config_entry, subentry)],
            config_subentry_id=subentry_id,
        )


class LocalAiConversationEntity(LocalAiEntity, conversation.ConversationEntity):
    """Local OpenAI LLM conversation agent."""

    _attr_name = None
    _attr_supports_streaming = True
    _preparing = False

    def __init__(self, entry: LocalAiConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the agent."""
        super().__init__(entry, subentry)
        if self.subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    @property
    def _parallel_tool_calls(self) -> bool | None:
        return resolve_parallel_tool_calls(self.options.get(CONF_PARALLEL_TOOL_CALLS))

    @property
    def _always_continue(self) -> bool:
        return self.options.get(
            CONF_ALWAYS_CONTINUE_CONVERSATION, CONF_ALWAYS_CONTINUE_CONVERSATION_DEFAULT
        )

    async def async_prepare(self, language: str | None = None) -> None:
        """Warm the server's prefix cache while Assist transcribes the command."""
        if not self.options.get(CONF_PROMPT_WARMUP) or self._preparing:
            return

        self._preparing = True
        try:
            async with asyncio.timeout(WARMUP_TIMEOUT_SECONDS):
                await self._async_warm_prompt(language)
        except Exception as err:
            # Unsupported request options and provider failures must not break Assist.
            LOGGER.debug("Skipping prompt warmup (%s)", type(err).__name__)
        finally:
            if self._warmup is not None:
                self._warmup.finished.set()
                self._warmup = None
            self._preparing = False

    async def _async_warm_prompt(self, language: str | None) -> None:
        """Prepare an isolated prompt without a user or conversation history."""
        # Preparation has no user to authorize admin-only tools.
        selected = self.options.get(CONF_LLM_HASS_API, [])
        if any(
            api.id in selected and api.requires_admin
            for api in llm.async_get_apis(self.hass)
        ):
            return

        # Assist provides only a language. An optional representative satellite
        # lets HA include the right tools (e.g. timers) and area instructions.
        user_input = conversation.ConversationInput(
            text="",
            context=Context(),
            language=language or self.hass.config.language,
            agent_id=self.entity_id,
            device_id=self.options.get(CONF_PROMPT_WARMUP_DEVICE),
            satellite_id=None,
            conversation_id=None,
        )
        chat_log = conversation.ChatLog(hass=self.hass, conversation_id="")
        await self._async_provide_llm_data(
            chat_log, user_input, self.options.get(CONF_PROMPT)
        )

        context = AgentContext()
        args = await self._async_build_model_args(
            chat_log,
            context,
            parallel_tool_calls=self._parallel_tool_calls,
            user_input=user_input,
            prepare=True,
        )
        system = args["messages"][0]
        if system["role"] != "system" or not system["content"]:
            return

        self._get_extra_body_args(context)
        # Custom output limits must not turn warmup into a full generation.
        for key in ("stream_options", "max_tokens", "max_completion_tokens", "n"):
            context.extra_body.pop(key, None)

        self._warmup = PromptWarmup(args["model"], system["content"], args.get("tools"))
        client = self.entry.runtime_data.with_options(max_retries=0)
        # Deliberately bypass the agent loop. Never execute returned tool calls.
        await client.chat.completions.create(
            **args, extra_body=context.extra_body, stream=False, max_tokens=1
        )

    async def _async_provide_llm_data(
        self,
        chat_log: conversation.ChatLog,
        user_input: conversation.ConversationInput,
        system_prompt: str | None,
    ) -> None:
        """Render the configured instructions and tools for this context."""
        options = self.options

        hass_apis = [api.id for api in llm.async_get_apis(self.hass)]

        # Filter out any tool providers that no longer exist
        llm_apis = options.get(CONF_LLM_HASS_API, [])
        llm_apis = [api for api in llm_apis if api in hass_apis]

        if self._always_continue and not llm_apis:
            # Inject our internal tooling for `stop_talking` as an API if no other tooling providers exist
            llm_apis = InternalToolApi(
                hass=self.hass,
                name="DOMAIN",
            )

        await chat_log.async_provide_llm_data(
            user_input.as_llm_context(DOMAIN),
            llm_apis,
            system_prompt,
            user_input.extra_system_prompt,
        )

        if (
            self._always_continue
            and not isinstance(llm_apis, InternalToolApi)
            # Matched by name, as benchmark turns wrap the tools
            and not any(
                tool.name == TOOL_NAME_STOP_TALKING for tool in chat_log.llm_api.tools
            )
        ):
            # Append our stop_talking tool to the existing tooling if tooling APIs were configured
            chat_log.llm_api.tools.append(StopTalkingTool())

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process the user input and call the API."""
        options = self.subentry.data
        system_prompt = options.get(CONF_PROMPT)
        if (benchmark_prompt := async_get_benchmark_prompt()) is not None:
            system_prompt = benchmark_prompt

        try:
            await self._async_provide_llm_data(chat_log, user_input, system_prompt)
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        # Only acts on benchmark turns, ensures actions are not executed
        async_wrap_benchmark_tools(chat_log)

        halt_conversation = await self._async_handle_chat_log(
            chat_log,
            user_input=user_input,
            parallel_tool_calls=self._parallel_tool_calls,
        )

        chat_log_result = conversation.async_get_result_from_chat_log(
            user_input, chat_log
        )

        if halt_conversation:
            # If we've received our stop_talking halt signal
            chat_log_result.continue_conversation = False
        elif self._always_continue:
            chat_log_result.continue_conversation = True

        return chat_log_result
