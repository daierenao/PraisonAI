"""Unit tests for opt-in proactive, cache-aware context compaction (Issue #9104).

Covers:
- Opt-in defaults and gating (requires context_compaction=True and honours proactive_precompute=False)
- Off-critical-path LLM summary precomputation on a dedicated daemon worker thread
- Survival across per-turn asyncio.run() event-loop boundaries
- Per-conversation precompute isolation for shared bots (interleaved users do not overwrite/cancel each other)
- Zero-stall swap on exact boundary match and multi-turn prefix growth
- Stale / diverged prefix discard, history swaps/replacements, and non-blocking synchronous fallback
- Per-conversation in-flight cap, consecutive failure cap, and foreground recovery
- Cooperative cancellation via InterruptController and cancel_precompute()
- Default LLM thresholds unchanged; opt-in cache-aware in-loop compaction and reserved output-limit enforcement
- Run-loop integration preserving BEFORE_COMPACTION / AFTER_COMPACTION hooks, deepcopy, fork, and clear_history
"""

import asyncio
import contextvars
import copy
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.compaction.compactor import ContextCompactor
from praisonaiagents.compaction.config import CompactionConfig
from praisonaiagents.compaction.strategy import CompactionStrategy
from praisonaiagents.config.feature_configs import ExecutionConfig


def _make_messages(n_turns: int, body_repeat: int = 25, prefix: str = "Turn"):
    """Build a conversation with deterministic, compressible turns."""
    messages = [{"role": "system", "content": "You are a coding assistant."}]
    for i in range(n_turns):
        messages.append({
            "role": "user",
            "content": f"{prefix} {i}: update module_{i}.py " + ("context " * body_repeat),
        })
        messages.append({
            "role": "assistant",
            "content": f"Updated module_{i}.py " + ("details " * body_repeat),
        })
    return messages


def _wait_for_precompute(compactor: ContextCompactor, timeout: float = 3.0) -> bool:
    """Test helper: wait for active daemon precompute worker threads to finish."""
    deadline = time.monotonic() + timeout
    while True:
        with compactor._precompute_lock:
            threads = [s.thread for s in compactor._in_flight.values() if s.thread is not None]
        alive = [th for th in threads if th.is_alive()]
        if not alive:
            with compactor._precompute_lock:
                if not compactor._in_flight:
                    return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if alive:
            alive[0].join(min(remaining, 0.2))
        else:
            time.sleep(0.01)


def _make_llm(*, cache_aware: bool = False):
    """Construct an LLM instance without invoking heavy __init__."""
    from praisonaiagents.llm.llm import LLM

    llm = LLM.__new__(LLM)
    llm.model = "gpt-4"
    llm._in_loop_compaction = True
    llm._cache_aware_compaction = cache_aware
    llm._clear_threshold_pct = 0.5
    llm._compact_threshold_pct = 0.8
    llm._loop_compactor = None
    llm._loop_compactor_model = None
    llm._loop_managed_tokens = {}
    llm._loop_cache_activity = {}
    llm._active_loop_conv_key_var = contextvars.ContextVar(
        "test_llm_loop_conv_key", default=None
    )
    return llm


# =============================================================================
# Opt-in config defaults, gating & validation
# =============================================================================


class TestProactiveConfig:
    def test_defaults_are_opt_in_and_roundtrip(self):
        cfg = CompactionConfig()
        assert cfg.proactive_precompute is False
        assert cfg.precompute_lead_pct == pytest.approx(0.10)
        assert cfg.prompt_cache_ttl_seconds == pytest.approx(300.0)
        assert cfg.cache_margin_seconds == pytest.approx(60.0)
        assert cfg.max_precompute_failures == 2
        assert ExecutionConfig().proactive_compaction is False

        custom = CompactionConfig(
            proactive_precompute=True,
            precompute_lead_pct=0.15,
            prompt_cache_ttl_seconds=240.0,
            cache_margin_seconds=45.0,
            max_precompute_failures=3,
        )
        exec_cfg = ExecutionConfig(
            context_compaction=True,
            compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
            proactive_compaction=custom,
        )
        restored = ExecutionConfig.from_dict(exec_cfg.to_dict())
        assert isinstance(restored.proactive_compaction, CompactionConfig)
        assert restored.proactive_compaction.proactive_precompute is True
        assert restored.proactive_compaction.precompute_lead_pct == pytest.approx(0.15)
        assert restored.proactive_compaction.max_precompute_failures == 3
        assert ExecutionConfig.from_dict(ExecutionConfig(proactive_compaction=True).to_dict()).proactive_compaction is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"precompute_lead_pct": -0.1},
            {"precompute_lead_pct": 1.0},
            {"prompt_cache_ttl_seconds": -1.0},
            {"cache_margin_seconds": -5.0},
            {"max_precompute_failures": -1},
        ],
    )
    def test_invalid_proactive_config_raises(self, kwargs):
        with pytest.raises(ValueError):
            CompactionConfig(**kwargs)

    def test_agent_opt_in_requires_context_compaction_and_honours_proactive_precompute_false(self):
        from praisonaiagents import Agent

        # 1. Default agent: opt-in off
        default_agent = Agent(name="default", instructions="Be concise", llm="gpt-4", output="silent")
        assert default_agent._proactive_compaction_config() is None
        c1 = default_agent._get_or_create_compactor(max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE)
        c2 = default_agent._get_or_create_compactor(max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE)
        assert c1 is not c2
        assert c1.config.proactive_precompute is False
        default_agent._llm_init_params = {"model": "gpt-4"}
        default_agent._llm_instance = None
        assert default_agent._ensure_llm_instance()._cache_aware_compaction is False

        # 2. proactive_compaction=True WITHOUT context_compaction=True must NOT opt in or alter LLM thresholds
        no_cc_agent = Agent(
            name="no-cc",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(context_compaction=False, proactive_compaction=True),
        )
        assert no_cc_agent._proactive_compaction_config() is None
        no_cc_agent._llm_init_params = {"model": "gpt-4"}
        no_cc_agent._llm_instance = None
        assert no_cc_agent._ensure_llm_instance()._cache_aware_compaction is False

        # 3. CompactionConfig(proactive_precompute=False) must be honoured (stays opted out)
        explicit_off = Agent(
            name="explicit-off",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=CompactionConfig(proactive_precompute=False, precompute_lead_pct=0.20),
            ),
        )
        assert explicit_off._proactive_compaction_config() is None
        oc = explicit_off._get_or_create_compactor(max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE)
        assert oc.config.proactive_precompute is False
        assert getattr(explicit_off, "_explicit_compactor", None) is None
        explicit_off._llm_init_params = {"model": "gpt-4"}
        explicit_off._llm_instance = None
        assert explicit_off._ensure_llm_instance()._cache_aware_compaction is False

        # 4. context_compaction=True + proactive_compaction=True opts in cleanly
        opt_in = Agent(
            name="opt-in",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=True,
            ),
        )
        assert opt_in._proactive_compaction_config() is True
        p1 = opt_in._get_or_create_compactor(max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE)
        p2 = opt_in._get_or_create_compactor(max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE)
        assert p1 is p2
        assert p1.config.proactive_precompute is True
        assert p1.config.enable_iterative_summary is False
        opt_in._llm_init_params = {"model": "gpt-4"}
        opt_in._llm_instance = None
        assert opt_in._ensure_llm_instance()._cache_aware_compaction is True

        # 5. CompactionConfig(proactive_precompute=True, ...) opts in with custom margins
        custom_on = Agent(
            name="custom-on",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=CompactionConfig(proactive_precompute=True, precompute_lead_pct=0.20),
            ),
        )
        pc = custom_on._get_or_create_compactor(max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE)
        assert pc.config.proactive_precompute is True
        assert pc.config.precompute_lead_pct == pytest.approx(0.20)
        assert pc.config.enable_iterative_summary is False


# =============================================================================
# Background precompute, asyncio.run survival & zero-stall swap
# =============================================================================


class TestBackgroundPrecompute:
    @pytest.mark.asyncio
    async def test_async_precompute_runs_off_critical_path_and_swaps_with_zero_stall(self):
        started = threading.Event()
        release = threading.Event()
        calls = 0

        async def slow_summarizer(prompt: str) -> str:
            nonlocal calls
            calls += 1
            started.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            return "Precomputed summary of older turns."

        messages_lead = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages_lead) / 0.94)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                target_tokens=int(max_tokens * 0.6),
                preserve_recent=2,
                proactive_precompute=True,
                precompute_lead_pct=0.10,
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )

        assert not compactor.needs_compaction(messages_lead)
        assert compactor.should_precompute(messages_lead)
        assert compactor.precompute(messages_lead) is True
        assert not compactor.has_ready_precomputed(messages_lead)

        assert await asyncio.to_thread(started.wait, 2.0)
        # Same conversation cannot start a duplicate in-flight precompute
        assert compactor.precompute(messages_lead) is False
        assert calls == 1

        release.set()
        assert await asyncio.to_thread(_wait_for_precompute, compactor, 2.0)
        assert compactor.has_ready_precomputed(messages_lead)

        messages_over = list(messages_lead) + [
            {"role": "user", "content": "Next turn crossing ceiling " + ("extra " * 30)},
            {"role": "assistant", "content": "Working on it."},
        ]
        assert compactor.count_total_tokens(messages_over) > max_tokens

        compacted, result = await compactor.compact_async(messages_over)
        assert calls == 1
        assert result.used_precomputed is True
        assert "Precomputed summary of older turns." in result.summary
        assert compacted[-2:] == messages_over[-2:]

    def test_background_precompute_survives_separate_asyncio_run_turns(self):
        """With one asyncio.run() per turn, Turn 1's background summary is NOT cancelled on loop exit."""
        calls = 0
        cancelled = False

        async def slow_summarizer(prompt: str) -> str:
            nonlocal calls, cancelled
            calls += 1
            try:
                await asyncio.sleep(0.08)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return "Survived across asyncio.run turns."

        messages_lead = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages_lead) / 0.94)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                target_tokens=int(max_tokens * 0.6),
                preserve_recent=2,
                proactive_precompute=True,
                precompute_lead_pct=0.10,
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )

        async def turn_1():
            assert compactor.precompute(messages_lead) is True

        asyncio.run(turn_1())
        assert _wait_for_precompute(compactor, timeout=3.0)
        assert cancelled is False
        assert calls == 1
        assert compactor.has_ready_precomputed(messages_lead)

        messages_over = list(messages_lead) + [
            {"role": "user", "content": "Turn 2 crossing ceiling " + ("extra " * 35)},
        ]

        async def turn_2():
            return await compactor.compact_async(messages_over)

        compacted, result = asyncio.run(turn_2())
        assert calls == 1
        assert result.used_precomputed is True
        assert "Survived across asyncio.run turns." in result.summary
        assert compacted[-1] == messages_over[-1]

    def test_sync_precompute_and_skip_without_llm_fn_or_below_lead(self):
        calls = 0

        async def summarizer(prompt: str) -> str:
            nonlocal calls
            calls += 1
            return "Sync-path precomputed summary."

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)

        # No llm_summarize_fn -> no model call to offload -> skips precompute
        no_llm = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        assert no_llm.should_precompute(messages) is False
        assert no_llm.precompute(messages) is False

        # Below lead threshold -> skips precompute
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )
        assert compactor.should_precompute(_make_messages(1, body_repeat=1)) is False

        # In lead zone -> precomputes in background and swaps synchronously
        assert compactor.precompute(messages) is True
        assert _wait_for_precompute(compactor, timeout=3.0)
        messages_over = list(messages) + [{"role": "user", "content": "Cross ceiling " + ("word " * 35)}]
        compacted, result = compactor.compact(messages_over)
        assert calls == 1
        assert result.used_precomputed is True
        assert "Sync-path precomputed summary." in result.summary
        assert compacted[-1] == messages_over[-1]

    @pytest.mark.asyncio
    async def test_in_flight_not_ready_and_diverged_prefix_fall_back_synchronously(self):
        bg_started = threading.Event()
        bg_hang = threading.Event()
        call_num = 0

        async def summarizer(prompt: str) -> str:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                bg_started.set()
                while not bg_hang.is_set():
                    await asyncio.sleep(0.01)
                return "never-finishes"
            return f"Summary #{call_num}"

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )

        # In-flight not ready -> falls back immediately without waiting
        assert compactor.precompute(messages) is True
        assert await asyncio.to_thread(bg_started.wait, 2.0)
        messages_over = list(messages) + [{"role": "user", "content": "Overflow " + ("tok " * 40)}]
        _, result = await asyncio.wait_for(compactor.compact_async(messages_over), timeout=2.0)
        assert result.used_precomputed is False
        assert "Summary #2" in result.summary
        bg_hang.set()
        await asyncio.to_thread(_wait_for_precompute, compactor, 2.0)

        # Diverged prefix (including non-content fields) -> discards stale summary and falls back
        messages[2]["reasoning_content"] = "initial reasoning"
        assert compactor.precompute(messages) is True
        assert await asyncio.to_thread(_wait_for_precompute, compactor, 2.0)
        assert compactor.has_ready_precomputed(messages) is True

        mutated = [dict(m) for m in messages] + [{"role": "user", "content": "Overflow " + ("word " * 40)}]
        mutated[2]["reasoning_content"] = "updated reasoning"
        assert compactor.has_ready_precomputed(mutated) is False
        _, result2 = await compactor.compact_async(mutated)
        assert result2.used_precomputed is False
        assert "Summary #4" in result2.summary


# =============================================================================
# Multi-user bot isolation & per-conversation precompute slots
# =============================================================================


class TestHistoryAndMultiUserIsolation:
    @pytest.mark.asyncio
    async def test_interleaved_users_on_shared_bot_keep_separate_precomputed_summaries(self):
        """Interleaved users sharing one Agent do not overwrite or cancel each other's precomputes."""
        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.hooks import HookEvent

        calls = 0

        async def fake_llm_summarize(prompt: str) -> str:
            nonlocal calls
            calls += 1
            if "ALICE" in prompt:
                return "Precomputed summary for Alice."
            if "BOB" in prompt:
                return "Precomputed summary for Bob."
            return "Other summary."

        class FakeHookRunner:
            async def execute(self, event, payload):
                return []

        alice_lead = _make_messages(6, body_repeat=20, prefix="ALICE")
        bob_lead = _make_messages(6, body_repeat=20, prefix="BOB")
        max_tok = int(ContextCompactor().count_total_tokens(alice_lead) / 0.94)

        owner = SimpleNamespace(
            name="shared-bot",
            llm="gpt-4",
            chat_history=[],
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=True,
                max_context_tokens=max_tok,
            ),
            interrupt_controller=InterruptController(),
            _hook_runner=FakeHookRunner(),
            _strict_hooks=True,
            _resolve_compaction_max_tokens=lambda cfg: max_tok,
            _create_llm_summarize_function=lambda **kw: fake_llm_summarize,
            _compaction_hook_payload=lambda msgs: SimpleNamespace(messages=msgs),
            _after_compaction_hook_payload=lambda res: res,
            _arun_pre_compaction_memory_flush=AsyncMock(return_value=None),
            _replace_chat_history=lambda msgs: None,
        )
        owner._proactive_compaction_config = ChatMixin._proactive_compaction_config.__get__(owner)
        owner._get_or_create_compactor = ChatMixin._get_or_create_compactor.__get__(owner)
        owner._reset_cached_compactors = ChatMixin._reset_cached_compactors.__get__(owner)
        owner._active_compaction_cancel_token = ChatMixin._active_compaction_cancel_token.__get__(owner)

        # Turn 1 (Alice in lead zone) -> schedules Alice's precompute
        assert await ChatMixin._apply_context_compaction_async(owner, alice_lead, HookEvent) is False
        # Turn 2 (Bob in lead zone on same bot) -> schedules Bob's precompute WITHOUT overwriting Alice's
        assert await ChatMixin._apply_context_compaction_async(owner, bob_lead, HookEvent) is False

        assert await asyncio.to_thread(_wait_for_precompute, owner._explicit_compactor, 3.0)
        assert calls == 2
        assert owner._explicit_compactor.has_ready_precomputed(alice_lead) is True
        assert owner._explicit_compactor.has_ready_precomputed(bob_lead) is True

        # Turn 3 (Alice crosses ceiling) -> swaps Alice's precomputed summary (0 extra LLM calls), keeps Bob's!
        alice_over = list(alice_lead) + [{"role": "user", "content": "ALICE overflow " + ("extra " * 35)}]
        assert await ChatMixin._apply_context_compaction_async(owner, alice_over, HookEvent) is True
        assert calls == 2
        assert any("Precomputed summary for Alice." in str(m.get("content", "")) for m in alice_over)
        assert all("BOB" not in str(m.get("content", "")) for m in alice_over)
        assert owner._explicit_compactor.has_ready_precomputed(bob_lead) is True

        # Turn 4 (Bob crosses ceiling) -> swaps Bob's precomputed summary (0 extra LLM calls)!
        bob_over = list(bob_lead) + [{"role": "user", "content": "BOB overflow " + ("extra " * 35)}]
        assert await ChatMixin._apply_context_compaction_async(owner, bob_over, HookEvent) is True
        assert calls == 2
        assert any("Precomputed summary for Bob." in str(m.get("content", "")) for m in bob_over)
        assert all("ALICE" not in str(m.get("content", "")) for m in bob_over)

    @pytest.mark.asyncio
    async def test_cached_compactor_does_not_leak_summary_across_history_swaps_or_replacements(self):
        """Swapping chat_history between users (BotSessionManager) or replacing history never leaks summaries."""
        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.hooks import HookEvent

        seen_prompts = []

        async def fake_llm_summarize(prompt: str) -> str:
            seen_prompts.append(prompt)
            if "ALICE_SECRET_TOKEN" in prompt:
                return "Summary for Alice (contains ALICE_SECRET_TOKEN)."
            if "BOB_FIRST_MESSAGE" in prompt:
                return "Summary for Bob (includes BOB_FIRST_MESSAGE)."
            if "CHARLIE_FRESH_MESSAGE" in prompt:
                return "Summary for Charlie (includes CHARLIE_FRESH_MESSAGE)."
            return "Generic summary."

        class FakeHookRunner:
            async def execute(self, event, payload):
                return []

        alice_history = _make_messages(6, body_repeat=22, prefix="ALICE")
        alice_history[1]["content"] = "ALICE_SECRET_TOKEN initial request " + ("alpha " * 25)
        max_tok = int(ContextCompactor().count_total_tokens(alice_history) * 0.75)

        owner = SimpleNamespace(
            name="bot-agent",
            llm="gpt-4",
            chat_history=[],
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=True,
                max_context_tokens=max_tok,
            ),
            interrupt_controller=InterruptController(),
            _hook_runner=FakeHookRunner(),
            _strict_hooks=True,
            _resolve_compaction_max_tokens=lambda cfg: max_tok,
            _create_llm_summarize_function=lambda **kw: fake_llm_summarize,
            _compaction_hook_payload=lambda msgs: SimpleNamespace(messages=msgs),
            _after_compaction_hook_payload=lambda res: res,
            _arun_pre_compaction_memory_flush=AsyncMock(return_value=None),
            _replace_chat_history=lambda msgs: None,
        )
        owner._proactive_compaction_config = ChatMixin._proactive_compaction_config.__get__(owner)
        owner._get_or_create_compactor = ChatMixin._get_or_create_compactor.__get__(owner)
        owner._reset_cached_compactors = ChatMixin._reset_cached_compactors.__get__(owner)
        owner._active_compaction_cancel_token = ChatMixin._active_compaction_cancel_token.__get__(owner)

        assert await ChatMixin._apply_context_compaction_async(owner, alice_history, HookEvent) is True
        assert owner._explicit_compactor._previous_summary is None
        assert owner._explicit_compactor._previous_summary_global_idx == 0

        bob_history = _make_messages(6, body_repeat=22, prefix="BOB")
        bob_history[1]["content"] = "BOB_FIRST_MESSAGE unique request " + ("beta " * 25)
        assert await ChatMixin._apply_context_compaction_async(owner, bob_history, HookEvent) is True
        assert "ALICE_SECRET_TOKEN" not in seen_prompts[-1]
        assert "BOB_FIRST_MESSAGE" in seen_prompts[-1]
        assert all("ALICE_SECRET_TOKEN" not in str(m.get("content", "")) for m in bob_history)
        assert any("BOB_FIRST_MESSAGE" in str(m.get("content", "")) for m in bob_history)

        charlie_history = _make_messages(6, body_repeat=22, prefix="CHARLIE")
        charlie_history[1]["content"] = "CHARLIE_FRESH_MESSAGE new session " + ("gamma " * 25)
        assert await ChatMixin._apply_context_compaction_async(owner, charlie_history, HookEvent) is True
        assert "ALICE_SECRET_TOKEN" not in seen_prompts[-1]
        assert "BOB_FIRST_MESSAGE" not in seen_prompts[-1]
        assert "CHARLIE_FRESH_MESSAGE" in seen_prompts[-1]


# =============================================================================
# Failure capping, cancellation & contextvars
# =============================================================================


class TestFailureCapAndCancellation:
    @pytest.mark.asyncio
    async def test_failed_precomputes_are_capped_and_foreground_recovery_resets_cap(self):
        should_fail = True
        attempts = 0

        async def flaky_summarizer(prompt: str) -> str:
            nonlocal attempts
            attempts += 1
            if should_fail:
                raise RuntimeError("transient LLM outage")
            return "Recovered summary."

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                preserve_recent=2,
                proactive_precompute=True,
                max_precompute_failures=2,
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=flaky_summarizer,
        )

        for expected in (1, 2):
            assert compactor.precompute(messages) is True
            assert await asyncio.to_thread(_wait_for_precompute, compactor, 2.0)
            assert attempts == expected
            assert not compactor.has_ready_precomputed(messages)

        assert compactor.should_precompute(messages) is False
        assert compactor.precompute(messages) is False
        assert attempts == 2

        should_fail = False
        messages_over = list(messages) + [{"role": "user", "content": "Overflow " + ("word " * 40)}]
        _, result = await compactor.compact_async(messages_over)
        assert "Recovered summary." in result.summary
        assert compactor._precompute_failures == 0

    @pytest.mark.asyncio
    async def test_interrupt_controller_and_cancel_precompute_settle_cleanly(self):
        started = threading.Event()
        cancelled = threading.Event()

        async def slow_summarizer(prompt: str) -> str:
            started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return "should not complete"

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )
        controller = InterruptController()

        assert compactor.precompute(messages, cancel_token=controller) is True
        assert await asyncio.to_thread(started.wait, 2.0)

        controller.request("user_stop")
        assert await asyncio.to_thread(cancelled.wait, 2.0)
        assert await asyncio.to_thread(_wait_for_precompute, compactor, 2.0)
        assert not compactor.has_ready_precomputed(messages)
        assert compactor._precompute_failures == 0
        # Already-cancelled token skips launching new precompute
        assert compactor.precompute(messages, cancel_token=controller) is False

    def test_precompute_propagates_contextvars_to_worker_thread(self):
        marker: contextvars.ContextVar[str] = contextvars.ContextVar("turn_marker", default="base")
        seen = []

        async def summarizer(prompt: str) -> str:
            seen.append(marker.get())
            return "summary"

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )
        token = marker.set("override-model")
        try:
            assert compactor.precompute(messages) is True
        finally:
            marker.reset(token)

        assert _wait_for_precompute(compactor, timeout=3.0)
        assert seen == ["override-model"]


# =============================================================================
# Run-loop, cache-aware in-loop & deepcopy/fork integration
# =============================================================================


class TestRunLoopAndCacheIntegration:
    def test_default_in_loop_keeps_existing_thresholds_even_with_cached_tokens(self, monkeypatch):
        """Without opt-in, a fresh prompt cache must NOT postpone Tier 1 tool-result clearing."""
        llm = _make_llm(cache_aware=False)
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
        while probe.count_total_tokens(messages) < 1050:
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "function": {"name": "f", "arguments": "{}"}}]})
            messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"tool output {i} " + ("payload " * 20)})
            i += 1
        assert 1000 <= probe.count_total_tokens(messages) < 1600

        llm._collect_token_metrics(
            {"usage": {"prompt_tokens": 1100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 900}}},
            "openai/gpt-4",
        )
        assert llm._loop_cache_activity == {}
        snapshot = [dict(m) for m in messages]
        assert llm._manage_context_in_loop(messages) != snapshot

    def test_opt_in_in_loop_defers_while_cache_fresh_and_scopes_per_conversation(self, monkeypatch):
        llm = _make_llm(cache_aware=True)
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))

        def make_tool_conv(tag: str, target_tokens: int):
            msgs = [{"role": "system", "content": f"sys-{tag}"}, {"role": "user", "content": f"task-{tag}"}]
            i = 0
            while probe.count_total_tokens(msgs) < target_tokens:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"{tag}{i}", "function": {"name": "f", "arguments": "{}"}}]})
                msgs.append({"role": "tool", "tool_call_id": f"{tag}{i}", "content": f"out {i} " + ("payload " * 20)})
                i += 1
            return msgs

        conv_a = [{"role": "system", "content": "sys-A"}, {"role": "user", "content": "task-A"}]
        assert llm._manage_context_in_loop(conv_a) == conv_a
        llm._collect_token_metrics(
            {"usage": {"prompt_tokens": 500, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 400}}},
            "openai/gpt-4",
        )

        conv_a = make_tool_conv("A", 1050)
        snapshot_a = [dict(m) for m in conv_a]
        # Conversation A has a fresh cache -> Tier 1 clearing deferred
        assert llm._manage_context_in_loop(conv_a) == snapshot_a

        # Conversation B has NO cache activity -> still clears immediately
        conv_b = make_tool_conv("B", 1050)
        snapshot_b = [dict(m) for m in conv_b]
        assert llm._manage_context_in_loop(conv_b) != snapshot_b

        # Once A's cache expires, A clears normally
        conv_key_a = llm._loop_conversation_key(conv_a)
        llm._loop_cache_activity[(conv_key_a, llm.model)] = time.monotonic() - 280.0
        assert llm._manage_context_in_loop(conv_a) != snapshot_a

    def test_opt_in_in_loop_enforces_reserved_output_limit_and_rebinds_conv_key(self, monkeypatch):
        """Reserved output limit applies before early returns, and rewrite rebinds _active_loop_conv_key_var."""
        llm = _make_llm(cache_aware=True)
        llm.max_tokens = 450  # 2000 - 450 = 1550 < compact_at (1600)
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
        while probe.count_total_tokens(messages) < 1555:
            messages.append({"role": "user", "content": f"Turn {i}: " + ("ctx " * 12)})
            messages.append({"role": "assistant", "content": f"Reply {i}: " + ("det " * 12)})
            i += 1
        tokens = probe.count_total_tokens(messages)
        assert 1550 <= tokens < 1600

        old_key = llm._loop_conversation_key(messages)
        llm._loop_cache_activity[(old_key, llm.model)] = time.monotonic()
        llm._loop_managed_tokens[old_key] = tokens - 20

        compacted = llm._manage_context_in_loop(messages)
        assert len(compacted) < len(messages)
        assert probe.count_total_tokens(compacted) < 1550

        new_key = llm._loop_conversation_key(compacted)
        assert new_key != old_key
        assert llm._active_loop_conv_key_var.get() == new_key
        llm._collect_token_metrics(
            {"usage": {"prompt_tokens": 600, "completion_tokens": 10, "cache_read_input_tokens": 500}},
            "anthropic/claude",
        )
        assert (new_key, llm.model) in llm._loop_cache_activity

        # Reserved limit below clear_at (2000 - 1200 = 800 < 1000) still triggers compaction
        llm2 = _make_llm(cache_aware=True)
        llm2.max_tokens = 1200
        monkeypatch.setattr(llm2, "_resolve_context_window", lambda: 2000)
        msgs2 = [{"role": "system", "content": "sys"}]
        j = 0
        while probe.count_total_tokens(msgs2) < 820:
            msgs2.append({"role": "user", "content": f"Turn {j}: " + ("ctx " * 12)})
            msgs2.append({"role": "assistant", "content": f"Reply {j}: " + ("det " * 12)})
            j += 1
        assert 800 <= probe.count_total_tokens(msgs2) < 1000
        compacted2 = llm2._manage_context_in_loop(msgs2)
        assert len(compacted2) < len(msgs2)
        assert probe.count_total_tokens(compacted2) < 800

    @pytest.mark.asyncio
    async def test_agent_apply_context_compaction_async_precomputes_and_preserves_hooks(self):
        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.hooks import HookEvent

        calls = 0

        async def fake_llm_summarize(prompt: str) -> str:
            nonlocal calls
            calls += 1
            return "Agent precomputed summary."

        events = []

        class FakeHookRunner:
            async def execute(self, event, payload):
                events.append((event, payload))

        messages_lead = _make_messages(6, body_repeat=20)
        max_tok = int(ContextCompactor().count_total_tokens(messages_lead) / 0.94)

        owner = SimpleNamespace(
            name="coder",
            llm="gpt-4",
            chat_history=[],
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=True,
            ),
            interrupt_controller=InterruptController(),
            _hook_runner=FakeHookRunner(),
            _strict_hooks=True,
            _resolve_compaction_max_tokens=lambda cfg: max_tok,
            _create_llm_summarize_function=lambda **kw: fake_llm_summarize,
            _compaction_hook_payload=lambda msgs: SimpleNamespace(messages=msgs),
            _after_compaction_hook_payload=lambda res: res,
            _arun_pre_compaction_memory_flush=AsyncMock(return_value=None),
        )
        owner._proactive_compaction_config = ChatMixin._proactive_compaction_config.__get__(owner)
        owner._get_or_create_compactor = ChatMixin._get_or_create_compactor.__get__(owner)
        owner._reset_cached_compactors = ChatMixin._reset_cached_compactors.__get__(owner)
        owner._active_compaction_cancel_token = ChatMixin._active_compaction_cancel_token.__get__(owner)

        assert await ChatMixin._apply_context_compaction_async(owner, messages_lead, HookEvent) is False
        assert events == []
        assert await asyncio.to_thread(_wait_for_precompute, owner._explicit_compactor, 2.0)
        assert calls == 1

        messages_over = list(messages_lead) + [
            {"role": "user", "content": "Cross ceiling now " + ("detail " * 35)},
            {"role": "assistant", "content": "Working on it."},
        ]
        assert await ChatMixin._apply_context_compaction_async(owner, messages_over, HookEvent) is True
        assert calls == 1
        assert [ev for ev, _ in events] == [HookEvent.BEFORE_COMPACTION, HookEvent.AFTER_COMPACTION]
        assert events[1][1].used_precomputed is True
        assert "Agent precomputed summary." in events[1][1].summary

    def test_deepcopy_fork_and_clear_history_isolate_compactors(self, monkeypatch):
        from praisonaiagents import Agent

        llm = _make_llm(cache_aware=True)
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)
        llm._manage_context_in_loop([{"role": "user", "content": "short"}])
        copied_compactor = copy.deepcopy(llm._loop_compactor)
        assert copied_compactor._precompute_lock is not llm._loop_compactor._precompute_lock
        copied_llm = copy.deepcopy(llm)
        assert copied_llm._loop_compactor is None
        assert copied_llm._loop_cache_activity == {}

        agent = Agent(
            name="worker",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(context_compaction=True, proactive_compaction=True),
        )
        compactor = agent._get_or_create_compactor(
            max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE
        )
        assert getattr(copy.deepcopy(agent), "_explicit_compactor", None) is None
        assert getattr(agent._fork_history(), "_explicit_compactor", None) is None
        assert getattr(agent, "_explicit_compactor", None) is compactor
        agent.clear_history()
        assert getattr(agent, "_explicit_compactor", None) is None
