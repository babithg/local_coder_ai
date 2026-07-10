"""Live token-stream listener, toggled via STREAM_VERBOSE=1.

Prints streamed tokens as they arrive, prefixed with the name of the agent
that is speaking (matched by event.agent_id).
"""

import sys

try:  # CrewAI >= 1.0
    from crewai.events import BaseEventListener, LLMStreamChunkEvent
except ImportError:  # CrewAI 0.x
    from crewai.utilities.events import LLMStreamChunkEvent
    from crewai.utilities.events.base_event_listener import BaseEventListener

from .config import get_settings


class TokenStreamListener(BaseEventListener):
    """Prints LLM stream chunks live, prefixed with the emitting agent's name.

    agent_names maps str(agent.id) -> display name.
    """

    def __init__(self, agent_names: dict[str, str]):
        self.agent_names = agent_names
        self._last_agent_id: str | None = None
        super().__init__()

    def setup_listeners(self, crewai_event_bus):
        @crewai_event_bus.on(LLMStreamChunkEvent)
        def on_stream_chunk(source, event):
            if not get_settings().stream_verbose:
                return
            agent_id = getattr(event, "agent_id", None)
            agent_id = str(agent_id) if agent_id is not None else None
            if agent_id != self._last_agent_id:
                name = self.agent_names.get(agent_id, agent_id or "unknown-agent")
                sys.stdout.write(f"\n\n[{name}] ")
                self._last_agent_id = agent_id
            sys.stdout.write(event.chunk or "")
            sys.stdout.flush()

    def reset(self) -> None:
        """Start the next stream on a fresh line/prefix."""
        self._last_agent_id = None
        if get_settings().stream_verbose:
            sys.stdout.write("\n")
            sys.stdout.flush()
