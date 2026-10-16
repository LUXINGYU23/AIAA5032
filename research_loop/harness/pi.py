"""Provider and fixed research-tool configuration for the Pi worker."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from .pi_guest import PiGuestRuntime
from .protocol import HarnessNetworkPolicy, HarnessWorkerConfig, HarnessToolExtension

@dataclass(frozen=True)
class PiHarnessConfig(HarnessWorkerConfig):
    base_url: str
    model: str
    guest_runtime: PiGuestRuntime
    tool_extensions: tuple[HarnessToolExtension, ...] = ()
    thinking: str = "off"
    network_policy: HarnessNetworkPolicy = field(default_factory=HarnessNetworkPolicy)
    history_tool_enabled: bool = False
    provider_request_body: dict[str, Any] = field(default_factory=dict)
    context_mode: str = "task"

    def __post_init__(self) -> None:
        if not self.base_url.strip() or not self.model.strip():
            raise ValueError("harness base_url and model are required")
        super().__post_init__()
        if self.context_mode not in {"task", "plain"}:
            raise ValueError("unknown Pi context mode")
        if self.context_mode == "plain" and (self.profile.skill_dirs or self.tool_extensions
                or self.history_tool_enabled or self.workspace_seed_dir or self.test_suite_dir):
            raise ValueError("plain Pi cannot receive task resources or tools")
        tool_names = [name for extension in self.tool_extensions for name in extension.tool_names]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError("harness tool names must be unique across extensions")
        if self.history_tool_enabled and "get_trial_history" in tool_names:
            raise ValueError("harness history tool name conflicts with a configured tool")
        ordinary_tools = {"read", "write", "bash", *tool_names}
        if self.history_tool_enabled:
            ordinary_tools.add("get_trial_history")
        if self.submission_contract.tool_name in ordinary_tools:
            raise ValueError("harness terminal tool conflicts with another available tool")
        unknown_budgets = set(self.limits.tool_call_budgets) - ordinary_tools
        if unknown_budgets:
            raise ValueError(
                "harness tool budgets reference unavailable tools: "
                + ", ".join(sorted(unknown_budgets))
            )
        if self.thinking not in {"off", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("unsupported harness thinking level")

    def initialize_payload(self) -> dict[str, Any]:
        return {
            **super().initialize_payload(),
            "baseUrl": self.base_url,
            "wireApi": "responses",
            "model": self.model,
            "thinking": self.thinking,
            "guestRuntime": self.guest_runtime.to_dict(),
            "toolExtensions": [extension.to_dict() for extension in self.tool_extensions],
            "networkPolicy": self.network_policy.to_dict(),
            "historyToolEnabled": self.history_tool_enabled,
            "providerRequestBody": self.provider_request_body,
            "contextMode": self.context_mode,
        }
