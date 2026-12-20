"""Tests for MorningDigestAgent."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from openjarvis.agents._stubs import AgentResult
from openjarvis.core.registry import AgentRegistry
from openjarvis.core.types import ToolResult


def test_morning_digest_registered():
    from openjarvis.agents.morning_digest import MorningDigestAgent

    AgentRegistry.register_value("morning_digest", MorningDigestAgent)
    assert AgentRegistry.contains("morning_digest")


def test_morning_digest_run(tmp_path):
    from openjarvis.agents.morning_digest import MorningDigestAgent

    mock_engine = MagicMock()
    mock_engine.generate.return_value = {
        "content": "Good morning sir. AtlasDB 1.0 was released.",
        "finish_reason": "stop",
        "usage": {},
    }

    # Mock collect result
    mock_collect_result = ToolResult(
        tool_name="digest_collect",
        content="=== WORLD ===\n[hackernews] AtlasDB 1.0 Released — 241 points\n",
        success=True,
        metadata={"total_items": 2},
    )

    # Mock TTS result
    mock_tts_result = ToolResult(
        tool_name="text_to_speech",
        content=str(tmp_path / "digest.mp3"),
        success=True,
        metadata={"audio_path": str(tmp_path / "digest.mp3")},
    )

    agent = MorningDigestAgent(
        mock_engine,
        "test-model",
        tools=[],
        persona="jarvis",
        sections=["world"],
        section_sources={"world": ["hackernews", "news_rss"]},
        digest_store_path=str(tmp_path / "digest.db"),
    )

    with patch.object(
        agent._executor,
        "execute",
        side_effect=[mock_collect_result, mock_tts_result],
    ):
        result = agent.run("Generate morning digest")

    assert isinstance(result, AgentResult)
    assert "Good morning" in result.content
    assert result.turns == 1
    assert len(result.tool_results) == 2
    assert set(result.metadata["sources_used"]) == {"hackernews", "news_rss"}
    prompt = "\n".join(
        message.text for message in mock_engine.generate.call_args.args[0]
    ).casefold()
    assert "world —" in prompt
    for forbidden in (
        "messages —|calendar —|health —|rebuttal|dinner at|group chat|"
        "slack|next meeting|readiness|hrv|weather"
    ).split("|"):
        assert forbidden not in prompt


def test_strip_doc_ids_hides_utc_instance_dates():
    from openjarvis.agents.morning_digest import _strip_doc_ids

    collected = (
        "=== CALENDAR ===\n"
        "[gcalendar id=gcalendar:abc_20261226T013000Z] "
        "Fri December 25, 8:30 PM — Book club (3 hours)\n"
        "[gmail id=gmail:18f9abc] From: A — Hi [draft id=x] stays\n"
        "[hackernews] Story — 10 points\n"
    )
    out = _strip_doc_ids(collected)

    assert "20261226" not in out
    assert "[gcalendar] Fri December 25, 8:30 PM — Book club" in out
    assert "[gmail] From: A — Hi [draft id=x] stays" in out
    assert "[hackernews] Story — 10 points" in out


def test_group_calendar_by_day():
    from openjarvis.agents.morning_digest import _group_calendar_by_day

    collected = (
        "=== MESSAGES ===\n"
        "[gmail] From: A — Hi\n"
        "\n"
        "=== CALENDAR ===\n"
        "[gcalendar] Mon December 21, 12:00 PM — Team sync (1 hour)\n"
        "[gcalendar] Mon December 21, 3:30 PM — Dentist (30 min)\n"
        "[gcalendar] Wed December 23, 8:30 PM — Book club (3 hours)\n"
        "\n"
        "=== WORLD ===\n"
        "[hackernews] Story — 10 points\n"
    )

    assert _group_calendar_by_day(collected) == (
        "=== MESSAGES ===\n"
        "[gmail] From: A — Hi\n"
        "\n"
        "=== CALENDAR ===\n"
        "Mon December 21:\n"
        "  - 12:00 PM — Team sync (1 hour)\n"
        "  - 3:30 PM — Dentist (30 min)\n"
        "Wed December 23:\n"
        "  - 8:30 PM — Book club (3 hours)\n"
        "\n"
        "=== WORLD ===\n"
        "[hackernews] Story — 10 points\n"
    )


def test_group_calendar_by_day_without_calendar_is_unchanged():
    from openjarvis.agents.morning_digest import _group_calendar_by_day

    text = "=== WORLD ===\n[hackernews] Story — 10 points\n"
    assert _group_calendar_by_day(text) == text


def test_load_persona():
    from openjarvis.agents.morning_digest import _load_persona

    # Nonexistent persona returns empty string
    result = _load_persona("nonexistent_persona_xyz")
    assert result == ""
