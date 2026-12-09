"""Constants for the Local OpenAI LLM integration."""

import logging

from homeassistant.components import ai_task
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.helpers import llm

DOMAIN = "local_openai"
LOGGER = logging.getLogger(__package__)

PLACEHOLDER_API_KEY = "local-openai"

CONF_RECOMMENDED = "recommended"
CONF_BASE_URL = "base_url"
CONF_SERVER_NAME = "server_name"
CONF_STRIP_EMOJIS = "strip_emojis"
CONF_MAX_MESSAGE_HISTORY = "max_message_history"
CONF_TEMPERATURE = "temperature"
CONF_PARALLEL_TOOL_CALLS = "parallel_tool_calls"
CONF_PARALLEL_TOOL_CALLS_ENABLED = "enabled"
CONF_PARALLEL_TOOL_CALLS_DISABLED = "disabled"
CONF_CHAT_TEMPLATE_OPTS = "chat_template_opts"
CONF_CHAT_TEMPLATE_KWARGS = "chat_template_kwargs"
CONF_REQUEST_BODY_OPTS = "request_body_opts"
CONF_REQUEST_BODY_PARAMETERS = "request_body_parameters"
CONF_PASS_SESSION_ID = "pass_session_id"  # noqa: S105
CONF_SERVER_OPTIONS = "server_options"
CONF_SERVER_TYPE = "server_type"
CONF_GENERIC_CONFIG = "generic_config"
CONF_LLAMACPP_CONFIG = "llamacpp_config"
CONF_LLAMACPP_ENABLE_THINKING = "llamacpp_enable_thinking"
CONF_LLAMACPP_THINKING_MODE = "llamacpp_thinking_mode"
CONF_LLAMACPP_THINKING_MODE_ALWAYS = "always"
CONF_LLAMACPP_THINKING_MODE_FIRST_LOOP = "first_loop"
CONF_LLAMACPP_INCLUDE_PRIOR_THINKING = "llamacpp_include_prior_thinking"
CONF_LLAMACPP_ID_SLOT = "llamacpp_id_slot"
CONF_LLAMACPP_TOP_P = "llamacpp_top_p"
CONF_LLAMACPP_TOP_K = "llamacpp_top_k"
CONF_LLAMACPP_MIN_P = "llamacpp_min_p"
CONF_LLAMACPP_REPEAT_PENALTY = "llamacpp_repeat_penalty"
CONF_LLAMACPP_PRESENCE_PENALTY = "llamacpp_presence_penalty"
CONF_LLAMACPP_USE_LOADED_MODEL = "llamacpp_use_loaded_model"
CONF_VLLM_CONFIG = "vllm_config"
CONF_VLLM_THINKING_TOKEN_BUDGET = "vllm_thinking_token_budget"  # noqa: S105
CONF_VLLM_THINKING_TOKEN_BUDGET_DEFAULT = 1024
CONF_VLLM_THINKING_MODE = "vllm_thinking_mode"
CONF_VLLM_THINKING_MODE_ALWAYS = "always"
CONF_VLLM_THINKING_MODE_FIRST_LOOP = "first_loop"
CONF_DEEPSEEK_CONFIG = "deepseek_config"
CONF_DEEPSEEK_REASONING_EFFORT = "deepseek_reasoning_effort"
CONF_DEEPSEEK_REASONING_EFFORT_HIGH = "high"
CONF_DEEPSEEK_REASONING_EFFORT_MAX = "max"
CONF_DEEPSEEK_REASONING_EFFORT_DEFAULT = CONF_DEEPSEEK_REASONING_EFFORT_HIGH
CONF_DEEPSEEK_THINKING_MODE = "deepseek_thinking_mode"
CONF_DEEPSEEK_THINKING_MODE_ALWAYS = "always"
CONF_DEEPSEEK_THINKING_MODE_FIRST_LOOP = "first_loop"
CONF_LOCALAI_CONFIG = "localai_config"
CONF_GOOGLE_GEMINI_CONFIG = "google_gemini_config"

SERVER_TYPE_GENERIC = "generic"
SERVER_TYPE_LLAMACPP = "llama_cpp"
SERVER_TYPE_VLLM = "vllm"
SERVER_TYPE_DEEPSEEK = "deepseek"
SERVER_TYPE_LOCALAI = "localai"
SERVER_TYPE_GOOGLE_GEMINI = "google_gemini"


SERVER_TYPE_OPTIONS = {
    SERVER_TYPE_GENERIC: "Generic OpenAI-Compatible",
    SERVER_TYPE_LLAMACPP: "llama.cpp",
    SERVER_TYPE_VLLM: "vLLM",
    SERVER_TYPE_DEEPSEEK: "DeepSeek Cloud",
    SERVER_TYPE_LOCALAI: "LocalAI",
    SERVER_TYPE_GOOGLE_GEMINI: "Google (Gemini)",
}

# Server types that may serve decision models through the TypeSafe-compatible /v1/systemone API
DECISION_SERVER_TYPES = (SERVER_TYPE_GENERIC, SERVER_TYPE_LLAMACPP)

CONF_ALWAYS_CONTINUE_CONVERSATION = "always_continue_conversation"
CONF_ALWAYS_CONTINUE_CONVERSATION_DEFAULT = False
CONF_NATIVE_CONVERSATION_FALLBACK = "native_conversation_fallback"
CONF_NATIVE_CONVERSATION_FALLBACK_DEFAULT = False

TOOL_NAME_STOP_TALKING = "stop_talking"

CONF_AI_TASK_SUPPORTED_ATTRIBUTES = "supported_attributes"
CONF_AI_TASK_SUPPORTED_ATTRIBUTE_OPTIONS = {
    "generate_data": ai_task.AITaskEntityFeature.GENERATE_DATA
    | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS,
    "generate_image": ai_task.AITaskEntityFeature.GENERATE_IMAGE
    | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS,
}

CONF_AI_TASK_TOOLS_SECTION = "tooling"

CONF_CONTENT_INJECTION_METHOD_SYSTEM = "System"
CONF_CONTENT_INJECTION_METHOD_ASSISTANT = "Assistant"
CONF_CONTENT_INJECTION_METHOD_USER = "User"
CONF_CONTENT_INJECTION_METHOD_TOOL = "Tool Result"

CONF_CONTENT_INJECTION_METHOD = "content_injection_method"
CONF_CONTENT_INJECTION_METHODS = [
    CONF_CONTENT_INJECTION_METHOD_SYSTEM,
    CONF_CONTENT_INJECTION_METHOD_TOOL,
    CONF_CONTENT_INJECTION_METHOD_ASSISTANT,
    CONF_CONTENT_INJECTION_METHOD_USER,
]

CONF_CUSTOM_HEADERS = "custom_headers"
CONF_SERVER_HEADERS = "server_headers"
CONF_WEAVIATE_OPTIONS = "weaviate_options"
CONF_WEAVIATE_HOST = "weaviate_host"
CONF_WEAVIATE_API_KEY = "weaviate_api_key"
CONF_WEAVIATE_CLASS_NAME = "weaviate_class_name"
CONF_WEAVIATE_MAX_RESULTS = "weaviate_max_results"
CONF_WEAVIATE_THRESHOLD = "weaviate_threshold"
CONF_WEAVIATE_HYBRID_SEARCH_ALPHA = "weaviate_hybrid_search_alpha"

CONF_WEAVIATE_DEFAULT_CLASS_NAME = "Homeassistant"
CONF_WEAVIATE_DEFAULT_THRESHOLD = 0.9
CONF_WEAVIATE_DEFAULT_MAX_RESULTS = 2
CONF_WEAVIATE_DEFAULT_HYBRID_SEARCH_ALPHA = 0.5
CONF_WEAVIATE_MAX_RESULTS_MAX = 10

RECOMMENDED_CONVERSATION_OPTIONS = {
    CONF_RECOMMENDED: True,
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_PROMPT: llm.DEFAULT_INSTRUCTIONS_PROMPT,
}

CONF_CONTEXT_INJECTION_TEMPLATE = "context_injection_template"

CONF_CONTEXT_INJECTION_TEMPLATE_DEFAULT = (
    "The current date and time is: `{{ now().strftime('%A %d %B, %Y') }}` "
    "at `{{ now().strftime('%-I:%M %p') }}`."
)

CONF_CONTEXT_INJECTION_OPTS = "context_injection_opts"
