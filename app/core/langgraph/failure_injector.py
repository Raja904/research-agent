"""Failure injection interceptor for agent reliability experiments."""

import asyncio
from contextvars import (
    ContextVar,
    Token,
)
from typing import (
    Any,
    Callable,
    Optional,
)

from app.core.logging import logger
from app.schemas.research_state import FailureInjectionConfig

_active_failure_config: ContextVar[Optional[FailureInjectionConfig]] = ContextVar(
    "_active_failure_config",
    default=None,
)
_active_trigger_counts: ContextVar[Optional[dict[str, int]]] = ContextVar(
    "_active_trigger_counts",
    default=None,
)


class FailureInjectionError(Exception):
    """Exception raised when an injected failure occurs."""

    pass


class FailureInjector:
    """Interception manager that evaluates active failure configurations."""

    @staticmethod
    def set_active_config(
        config: Optional[FailureInjectionConfig | dict[str, Any]],
    ) -> tuple[Token[Optional[FailureInjectionConfig]], Token[Optional[dict[str, int]]]]:
        """Bind failure configuration to the current async execution context."""
        parsed: Optional[FailureInjectionConfig]
        if isinstance(config, dict):
            parsed = FailureInjectionConfig(**config)
        else:
            parsed = config
        cfg_token = _active_failure_config.set(parsed)
        count_token = _active_trigger_counts.set({})
        return cfg_token, count_token

    @staticmethod
    def reset_active_config(
        tokens: tuple[Token[Optional[FailureInjectionConfig]], Token[Optional[dict[str, int]]]],
    ) -> None:
        """Restore previous failure configuration context tokens."""
        cfg_token, count_token = tokens
        _active_failure_config.reset(cfg_token)
        _active_trigger_counts.reset(count_token)

    @staticmethod
    def get_active_config() -> Optional[FailureInjectionConfig]:
        """Return the failure configuration bound to the current async context."""
        return _active_failure_config.get()

    @classmethod
    async def maybe_intercept_tool(
        cls,
        tool_name: str,
        config: Optional[FailureInjectionConfig],
        tool_func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Conditionally intercepts a tool execution to inject configured failure modes.

        Args:
            tool_name: Name of the tool being executed.
            config: The active failure configuration, if any (falls back to ContextVar).
            tool_func: The actual async callable of the tool.
            *args: Positional arguments for the tool.
            **kwargs: Keyword arguments for the tool.

        Returns:
            The tool result (or modified/simulated result).

        Raises:
            FailureInjectionError: When simulating hard exceptions (timeouts, 429s, 500s).
        """
        effective_config = config if config is not None else cls.get_active_config()
        if not effective_config or not effective_config.failure_mode:
            return await tool_func(*args, **kwargs)

        # Check if this tool is targeted (or if all tools are targeted)
        if effective_config.target_tool and effective_config.target_tool != tool_name:
            return await tool_func(*args, **kwargs)

        counts = _active_trigger_counts.get()
        call_count = 1
        if counts is not None:
            call_count = counts.get(tool_name, 0) + 1
            counts[tool_name] = call_count

        max_triggers = effective_config.parameters.get("max_triggers")
        if isinstance(max_triggers, int) and call_count > max_triggers:
            return await tool_func(*args, **kwargs)

        mode = effective_config.failure_mode
        logger.warning(
            "failure_injection_triggered",
            tool=tool_name,
            failure_mode=mode,
            target_tool=effective_config.target_tool,
            call_count=call_count,
        )

        if mode == "timeout":
            delay = float(effective_config.parameters.get("delay_seconds", 2.0))
            await asyncio.sleep(delay)
            raise FailureInjectionError(
                f"Simulated HTTP 504 Gateway Timeout: request timed out in tool {tool_name}"
            )

        if mode == "rate_limit_429":
            raise FailureInjectionError(f"Simulated HTTP 429 Too Many Requests in tool: {tool_name}")

        if mode in ("http_500", "server_error_500"):
            raise FailureInjectionError(f"Simulated HTTP 500 Internal Server Error in tool: {tool_name}")

        if mode == "http_404":
            raise FailureInjectionError(f"Simulated HTTP 404 Not Found in tool: {tool_name}")

        if mode == "transient_empty":
            logger.info("simulating_transient_empty_tool_response", tool=tool_name, call_count=call_count)
            if call_count == 1:
                return [] if "search" in tool_name or "issues" in tool_name else {}
            return await tool_func(*args, **kwargs)

        if mode == "empty_response":
            logger.info("simulating_empty_tool_response", tool=tool_name)
            return [] if "search" in tool_name or "issues" in tool_name else {}

        if mode == "corrupted_data":
            logger.info("simulating_corrupted_tool_data", tool=tool_name)
            return {"error": "CORRUPTED_PAYLOAD_UNPARSEABLE", "raw_corrupt_bytes": "0xDEADBEEF"}

        # If no tool-specific failure matched, proceed normally
        return await tool_func(*args, **kwargs)

    @classmethod
    def should_inject_node_failure(
        cls,
        node_name: str,
        config: Optional[FailureInjectionConfig | dict[str, Any]],
    ) -> Optional[str]:
        """Check if a specific node should alter its behavior due to failure injection.

        Args:
            node_name: The name of the currently executing graph node.
            config: Active failure injection config (falls back to ContextVar).

        Returns:
            The failure mode string if matched, otherwise None.
        """
        parsed: Optional[FailureInjectionConfig]
        if isinstance(config, dict):
            parsed = FailureInjectionConfig(**config)
        else:
            parsed = config if config is not None else cls.get_active_config()

        if not parsed or not parsed.failure_mode:
            return None

        if parsed.target_node and parsed.target_node == node_name:
            logger.warning(
                "node_failure_injection_matched",
                node=node_name,
                failure_mode=parsed.failure_mode,
            )
            return parsed.failure_mode

        return None

