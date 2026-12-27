"""OneClick Harness — One-line, model-adaptive, production-grade AI Agent Harness."""

from .adapters.anthropic_adapter import AnthropicSDKAdapter, build_anthropic_payload
from .adapters.base import ModelAdapter
from .adapters.gemini_adapter import GeminiSDKAdapter, build_gemini_payload
from .adapters.openai_adapter import OpenAISDKAdapter, serialize_openai_messages
from .agent import Agent, create_agent
from .catalog.live_registry import LiveModelCatalog, global_model_catalog
from .checkpoint import CheckpointManager, ToolCallState, TurnCheckpoint
from .context.artifacts import maybe_offload_tool_output, slice_artifact_content
from .context.engine import (
    AdaptiveContextBudget,
    build_adaptive_context_messages,
    compute_cache_plan,
    prune_in_loop_tool_messages,
    resolve_adaptive_budget,
)
from .guard import (
    StreamMarkupGuard,
    append_harness_steering_note,
    flatten_tool_history_for_plain_text_fallback,
    parse_leaked_dsml_tool_calls,
    resolve_step_tool_policy,
)
from .hooks import (
    AfterModelEvent,
    AfterToolEvent,
    ApprovalGateHook,
    BeforeModelEvent,
    BeforeToolEvent,
    DuplicateToolCallGuardHook,
    Hook,
    HookContext,
    HookRegistry,
    Steering,
)
from .mcp.client import MCPClient, MCPServerConfig
from .protocols.drivers import (
    classify_upstream_400_fallback,
    detect_provider_family,
    resolve_runtime_profile,
)
from .router.failover import FailoverRouter, KeyHealthRegistry, RouteEndpoint
from .stores.memory import (
    ArtifactStore,
    BudgetStore,
    CheckpointStore,
    FailOpenMemoryManager,
    FileArtifactStore,
    FileCheckpointStore,
    FileMemoryBackend,
    MemoryArtifactStore,
    MemoryBudgetStore,
    MemoryCheckpointStore,
)
from .subagent.delegator import BudgetSlice
from .tools.registry import RegisteredTool, ToolRegistry, tool
from .tools.scanner import DiscoveredSkill, ScanReport, scan_workspace_extensions
from .types import (
    CachePlan,
    CanonicalMessage,
    ImagePart,
    InterruptRequest,
    ModelRuntimeProfile,
    ModelStepResponse,
    RunResult,
    StreamEvent,
    TextPart,
    ThinkingCapability,
    ThinkingMode,
    ToolCall,
    ToolExecutionResult,
    ToolSpec,
    UsageStats,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Agent",
    "create_agent",
    "tool",
    "Steering",
    "Hook",
    "HookContext",
    "HookRegistry",
    "BeforeModelEvent",
    "AfterModelEvent",
    "BeforeToolEvent",
    "AfterToolEvent",
    "ApprovalGateHook",
    "DuplicateToolCallGuardHook",
    "ModelAdapter",
    "OpenAISDKAdapter",
    "AnthropicSDKAdapter",
    "GeminiSDKAdapter",
    "build_anthropic_payload",
    "build_gemini_payload",
    "serialize_openai_messages",
    "FailoverRouter",
    "RouteEndpoint",
    "KeyHealthRegistry",
    "LiveModelCatalog",
    "global_model_catalog",
    "resolve_runtime_profile",
    "detect_provider_family",
    "classify_upstream_400_fallback",
    "AdaptiveContextBudget",
    "resolve_adaptive_budget",
    "compute_cache_plan",
    "build_adaptive_context_messages",
    "prune_in_loop_tool_messages",
    "maybe_offload_tool_output",
    "slice_artifact_content",
    "StreamMarkupGuard",
    "parse_leaked_dsml_tool_calls",
    "resolve_step_tool_policy",
    "flatten_tool_history_for_plain_text_fallback",
    "append_harness_steering_note",
    "CheckpointManager",
    "TurnCheckpoint",
    "ToolCallState",
    "ToolRegistry",
    "RegisteredTool",
    "scan_workspace_extensions",
    "ScanReport",
    "DiscoveredSkill",
    "MCPClient",
    "MCPServerConfig",
    "BudgetSlice",
    "ArtifactStore",
    "MemoryArtifactStore",
    "FileArtifactStore",
    "CheckpointStore",
    "MemoryCheckpointStore",
    "FileCheckpointStore",
    "FailOpenMemoryManager",
    "FileMemoryBackend",
    "BudgetStore",
    "MemoryBudgetStore",
    "ModelRuntimeProfile",
    "ThinkingCapability",
    "ThinkingMode",
    "CachePlan",
    "CanonicalMessage",
    "TextPart",
    "ImagePart",
    "ToolCall",
    "ToolSpec",
    "ToolExecutionResult",
    "ModelStepResponse",
    "UsageStats",
    "InterruptRequest",
    "StreamEvent",
    "RunResult",
]
