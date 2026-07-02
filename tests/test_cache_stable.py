"""Acceptance tests for deterministic, prefix-stable /v1/compress output.

The gateway sends only ``{"messages": [...], "model": "..."}`` — no config in
the request body. Everything cache-stable comes from sidecar STARTUP config:

    HEADROOM_MODE=cache                      # protect_recent_reads_fraction stays 0.0 (protect-all)
    HEADROOM_PROTECT_RECENT=0                # disable distance-from-end recent-code gate
    HEADROOM_PROTECT_ANALYSIS_CONTEXT=0      # disable analysis-intent protection (reads last user msg)
    HEADROOM_MIN_RATIO=0.75                  # fixed acceptance threshold (collapses pressure interpolation)
    HEADROOM_NET_COST_POLICY unset           # (default) suffix-token mutation gate stays off
    HEADROOM_SAVINGS_PROFILE unset           # profiles set a partial read_protection_window (position-dependent)
    headroom proxy --no-read-lifecycle       # CLI flag: no stale/superseded Read rewrites (backward reference)

Prefix stability contract: if M2 = M1 + newer turns, then compress(M2).messages
starts with compress(M1).messages, message-wise byte-identical.
"""

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app
from headroom.transforms.compression_units import find_content_router

MODEL = "gpt-4o"  # 128K context: pressure differs meaningfully between M1 and M2

# ProxyConfig exactly as `headroom proxy --no-read-lifecycle` builds it from the
# env vars in the module docstring (cli/proxy.py: mode/protect_recent/
# protect_analysis_context/min_compression_ratio; read_lifecycle from the flag).
CACHE_STABLE_CONFIG = {
    "mode": "cache",
    "read_lifecycle": False,
    "protect_recent": 0,
    "protect_analysis_context": False,
    "min_compression_ratio": 0.75,
    # test hygiene only (no bearing on compression output)
    "cache_enabled": False,
    "rate_limit_enabled": False,
    "cost_tracking_enabled": False,
    "log_requests": False,
}

DEFAULT_CONFIG = {
    "cache_enabled": False,
    "rate_limit_enabled": False,
    "cost_tracking_enabled": False,
    "log_requests": False,
}


# ---------------------------------------------------------------------------
# Transcript builders — realistic multi-turn tool-using conversations with
# several-KB tool results so compression actually fires.
# ---------------------------------------------------------------------------


def _big_json(n: int, seed: str) -> str:
    """A several-KB JSON tool result (SmartCrusher territory)."""
    return json.dumps(
        [
            {
                "id": i,
                "name": f"{seed}-item-{i}",
                "status": "ok" if i % 7 else "failed",
                "path": f"/srv/data/{seed}/file_{i}.txt",
                "size_bytes": 1000 + i * 37,
                "detail": (
                    f"processed shard {i} of batch {seed} with checksum {i * 2654435761 % 100000}"
                ),
            }
            for i in range(n)
        ]
    )


def _file_content(name: str, lines: int = 120) -> str:
    """A several-KB file-read payload (> ReadLifecycleConfig.min_size_bytes)."""
    return "\n".join(
        f"{i + 1}\tdef handler_{i}(req):  # {name} line {i} of module with logic"
        for i in range(lines)
    )


def openai_m1() -> list[dict]:
    """OpenAI format: Read of /app/alpha.py + two large Bash JSON results."""
    return [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Investigate the batch failures."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_read1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "/app/alpha.py"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_read1", "content": _file_content("alpha")},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_bash1",
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": json.dumps({"command": "python batch.py"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_bash1", "content": _big_json(120, "batchA")},
        {"role": "assistant", "content": "I see failures in shard 7."},
        {"role": "user", "content": "Dig into the second batch too."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_bash2",
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": json.dumps({"command": "python batch.py --two"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_bash2", "content": _big_json(140, "batchB")},
    ]


OPENAI_READ_IDX = 3  # index of the Read tool result in openai_m1()


def openai_m2() -> list[dict]:
    """M1 + newer turns. The killer case: the new turn EDITS /app/alpha.py,
    which M1 already Read — read_lifecycle would rewrite the OLD Read bytes."""
    return openai_m1() + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_edit1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": json.dumps(
                            {
                                "file_path": "/app/alpha.py",
                                "old_string": "handler_7",
                                "new_string": "handler_seven",
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_edit1", "content": "Edit applied successfully."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_bash3",
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": json.dumps({"command": "python batch.py --three"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_bash3", "content": _big_json(130, "batchC")},
    ]


def anthropic_m1() -> list[dict]:
    """Anthropic content-block format: tool_use / tool_result blocks."""
    return [
        {"role": "user", "content": "Investigate the batch failures."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Reading the module first."},
                {
                    "type": "tool_use",
                    "id": "toolu_read1",
                    "name": "Read",
                    "input": {"file_path": "/app/alpha.py"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_read1",
                    "content": _file_content("alpha"),
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_bash1",
                    "name": "Bash",
                    "input": {"command": "python batch.py"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_bash1",
                    "content": _big_json(120, "batchA"),
                }
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Failures in shard 7."}]},
        {"role": "user", "content": "Dig into the second batch too."},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_bash2",
                    "name": "Bash",
                    "input": {"command": "python batch.py --two"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_bash2",
                    "content": _big_json(140, "batchB"),
                }
            ],
        },
    ]


ANTHROPIC_READ_IDX = 2  # index of the Read tool_result message in anthropic_m1()


def anthropic_m2() -> list[dict]:
    """M1 + newer turns, including an Edit of the file Read in M1."""
    return anthropic_m1() + [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_edit1",
                    "name": "Edit",
                    "input": {
                        "file_path": "/app/alpha.py",
                        "old_string": "handler_7",
                        "new_string": "handler_seven",
                    },
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_edit1",
                    "content": "Edit applied successfully.",
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_bash3",
                    "name": "Bash",
                    "input": {"command": "python batch.py --three"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_bash3",
                    "content": _big_json(130, "batchC"),
                }
            ],
        },
    ]


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Startup env the recipe requires to be UNSET."""
    monkeypatch.delenv("HEADROOM_NET_COST_POLICY", raising=False)
    monkeypatch.delenv("HEADROOM_SAVINGS_PROFILE", raising=False)


@pytest.fixture
def cache_stable_client():
    app = create_app(ProxyConfig(**CACHE_STABLE_CONFIG))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def default_client():
    app = create_app(ProxyConfig(**DEFAULT_CONFIG))
    with TestClient(app) as c:
        yield c


def compress(client: TestClient, messages: list[dict]) -> dict:
    resp = client.post("/v1/compress", json={"messages": messages, "model": MODEL})
    assert resp.status_code == 200, resp.text
    return resp.json()


def canon(msg: dict) -> str:
    return json.dumps(msg, sort_keys=True)


def assert_message_prefix(shorter: list[dict], longer: list[dict]) -> None:
    assert len(longer) >= len(shorter)
    for i, (a, b) in enumerate(zip(shorter, longer)):
        assert canon(a) == canon(b), (
            f"prefix broken at message {i}:\n M1: {canon(a)[:400]}\n M2: {canon(b)[:400]}"
        )


def assert_compression_fired(result: dict, original: list[dict]) -> None:
    """Tests are meaningless if nothing was compressed — guard against that.

    Byte-diff based rather than tokens_saved: the pipeline's final
    count_messages() does not count content-block lists, so Anthropic-format
    input reports tokens_saved=0 even when compression fired (pre-existing
    metrics quirk, unrelated to stability).
    """
    assert any("smart_crusher" in t for t in result["transforms_applied"]), result[
        "transforms_applied"
    ]
    assert json.dumps(result["messages"], sort_keys=True) != json.dumps(original, sort_keys=True)


# ---------------------------------------------------------------------------
# 1. Determinism: same input twice → byte-identical output
# ---------------------------------------------------------------------------


class TestDeterminism:
    @pytest.mark.parametrize("build", [openai_m1, anthropic_m1], ids=["openai", "anthropic"])
    def test_same_input_twice_is_byte_identical(self, cache_stable_client, build):
        a = compress(cache_stable_client, build())
        b = compress(cache_stable_client, build())
        assert_compression_fired(a, build())
        assert json.dumps(a["messages"], sort_keys=True) == json.dumps(
            b["messages"], sort_keys=True
        )
        assert a["tokens_before"] == b["tokens_before"]
        assert a["tokens_after"] == b["tokens_after"]


# ---------------------------------------------------------------------------
# 2. Prefix stability: compress(M1) is a message-wise byte prefix of compress(M2)
# ---------------------------------------------------------------------------


class TestPrefixStability:
    @pytest.mark.parametrize(
        ("build_m1", "build_m2", "read_idx"),
        [
            (openai_m1, openai_m2, OPENAI_READ_IDX),
            (anthropic_m1, anthropic_m2, ANTHROPIC_READ_IDX),
        ],
        ids=["openai", "anthropic"],
    )
    def test_extension_preserves_compressed_prefix(
        self, cache_stable_client, build_m1, build_m2, read_idx
    ):
        r1 = compress(cache_stable_client, build_m1())
        r2 = compress(cache_stable_client, build_m2())
        assert_compression_fired(r1, build_m1())
        assert_compression_fired(r2, build_m2())

        c1, c2 = r1["messages"], r2["messages"]
        assert len(c1) == len(build_m1())
        assert len(c2) == len(build_m2())
        assert_message_prefix(c1, c2)

        # Killer case: M2's new turn Edits /app/alpha.py, which M1 Read.
        # The old Read's bytes in compress(M2) must be UNCHANGED — no
        # stale-marker rewrite (that backward reference is what
        # --no-read-lifecycle removes).
        assert canon(c2[read_idx]) == canon(c1[read_idx])
        assert "stale" not in canon(c2[read_idx])
        assert "Retrieve original: hash=" not in canon(c2[read_idx])

    def test_prefix_stable_across_fresh_process_state(self):
        """Same request against two separately constructed apps (no shared
        in-process caches) still yields identical bytes — the guarantee a
        stateless sidecar fleet needs."""
        app_a = create_app(ProxyConfig(**CACHE_STABLE_CONFIG))
        app_b = create_app(ProxyConfig(**CACHE_STABLE_CONFIG))
        with TestClient(app_a) as ca, TestClient(app_b) as cb:
            r1 = compress(ca, openai_m1())
            r2 = compress(cb, openai_m2())
        assert_message_prefix(r1["messages"], r2["messages"])


# ---------------------------------------------------------------------------
# 3. Config gate proof: DEFAULT startup config rewrites the earlier Read after
#    a later Edit; cache-stable config keeps it byte-identical.
# ---------------------------------------------------------------------------


class TestConfigGate:
    def test_default_config_rewrites_earlier_read_on_later_edit(self, default_client):
        m1, m2 = openai_m1(), openai_m2()
        r1 = compress(default_client, m1)
        r2 = compress(default_client, m2)

        # In M1 the Read is fresh — untouched.
        assert canon(r1["messages"][OPENAI_READ_IDX]) == canon(m1[OPENAI_READ_IDX])
        # In M2 the same Read got rewritten to a stale marker (backward
        # reference from the NEW Edit turn into OLD bytes) → prefix broken.
        rewritten = r2["messages"][OPENAI_READ_IDX]["content"]
        assert "stale" in rewritten
        assert "Retrieve original: hash=" in rewritten
        assert canon(r2["messages"][OPENAI_READ_IDX]) != canon(r1["messages"][OPENAI_READ_IDX])

    def test_cache_stable_config_keeps_read_bytes_identical(self, cache_stable_client):
        r1 = compress(cache_stable_client, openai_m1())
        r2 = compress(cache_stable_client, openai_m2())
        assert canon(r2["messages"][OPENAI_READ_IDX]) == canon(r1["messages"][OPENAI_READ_IDX])
        # The Read passes through verbatim (excluded tool, protect-all window).
        assert canon(r1["messages"][OPENAI_READ_IDX]) == canon(openai_m1()[OPENAI_READ_IDX])


# ---------------------------------------------------------------------------
# 4. Handler response shape intact
# ---------------------------------------------------------------------------


class TestResponseShape:
    def test_metrics_fields_present_and_consistent(self, cache_stable_client):
        r = compress(cache_stable_client, openai_m1())
        for key in (
            "messages",
            "tokens_before",
            "tokens_after",
            "tokens_saved",
            "compression_ratio",
            "transforms_applied",
            "ccr_hashes",
        ):
            assert key in r, f"missing {key}"
        assert r["tokens_saved"] == r["tokens_before"] - r["tokens_after"]
        assert r["tokens_saved"] > 0  # string-content format counts properly
        assert 0 < r["compression_ratio"] <= 1.0
        assert r["compression_ratio"] == pytest.approx(r["tokens_after"] / r["tokens_before"])


# ---------------------------------------------------------------------------
# 5. Startup threading: the recipe's config actually reaches the router
# ---------------------------------------------------------------------------


class TestStartupThreading:
    def test_router_reflects_cache_stable_startup_config(self):
        app = create_app(ProxyConfig(**CACHE_STABLE_CONFIG))
        router = find_content_router(app.state.proxy.openai_pipeline)
        assert router is not None
        # min_ratio interpolation collapsed to a constant
        assert router.config.min_ratio_relaxed == 0.75
        assert router.config.min_ratio_aggressive == 0.75
        # read_lifecycle disabled (no backward-reference rewrites)
        assert router.config.read_lifecycle.enabled is False
        # cache mode: protect-all excluded-tool window (position-independent)
        assert router.config.protect_recent_reads_fraction == 0.0

    def test_default_token_mode_uses_partial_read_window(self):
        """Documents why HEADROOM_MODE=cache is part of the recipe: token
        mode sets a message-count-scaled window (position-dependent)."""
        app = create_app(ProxyConfig(**DEFAULT_CONFIG))
        router = find_content_router(app.state.proxy.openai_pipeline)
        assert router.config.protect_recent_reads_fraction == pytest.approx(0.3)

    def test_min_ratio_env_parses_like_cli(self, monkeypatch):
        """HEADROOM_MIN_RATIO env → ProxyConfig.min_compression_ratio uses the
        CLI's float-optional parser (cli/proxy.py)."""
        from headroom.cli.proxy import _get_env_float_optional

        monkeypatch.setenv("HEADROOM_MIN_RATIO", "0.75")
        assert _get_env_float_optional("HEADROOM_MIN_RATIO") == 0.75
        monkeypatch.delenv("HEADROOM_MIN_RATIO")
        assert _get_env_float_optional("HEADROOM_MIN_RATIO") is None


# ---------------------------------------------------------------------------
# Rolling cache_control markers (Claude Code behavior).
#
# Claude Code marks the newest content block with cache_control and moves the
# marker forward every turn. The default skip-if-marked protection makes a
# block's bytes flip one turn later (uncompressed while marked, compressed
# once the marker moves on) — a guaranteed prefix bust. With
# compress_marked_blocks the decision is a pure function of content: the block
# is compressed identically from first sight, marker key preserved.
# ---------------------------------------------------------------------------

MARKED_CONFIG = {**CACHE_STABLE_CONFIG, "compress_marked_blocks": True}


@pytest.fixture
def marked_client():
    app = create_app(ProxyConfig(**MARKED_CONFIG))
    with TestClient(app) as c:
        yield c


def _marked_turns(n: int) -> list[dict]:
    """Anthropic-block transcript; newest tool_result carries cache_control."""
    msgs = [{"role": "user", "content": [{"type": "text", "text": "run the batches"}]}]
    for i in range(n):
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"Running batch {i}"},
                    {
                        "type": "tool_use",
                        "id": f"toolu_{i}",
                        "name": "Bash",
                        "input": {"command": f"python batch.py --{i}"},
                    },
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_{i}",
                        "content": _big_json(120 + i, f"marked{i}"),
                    }
                ],
            }
        )
    # rolling marker on the newest tool_result block, like Claude Code
    msgs[-1]["content"][0]["cache_control"] = {"type": "ephemeral"}
    return msgs


def test_marked_block_compressed_at_first_sight(marked_client):
    m1 = _marked_turns(3)
    out = compress(marked_client, m1)["messages"]
    marked_in = m1[-1]["content"][0]
    marked_out = out[-1]["content"][0]
    assert marked_out.get("cache_control") == {"type": "ephemeral"}, (
        "cache_control key must survive compression"
    )
    assert marked_out["content"] != marked_in["content"], (
        "marked block should be compressed at first sight"
    )


def test_rolling_marker_prefix_stable(marked_client):
    out1 = compress(marked_client, _marked_turns(3))["messages"]
    out2 = compress(marked_client, _marked_turns(4))["messages"]
    # turn 4 moved the marker off turn 3's tool_result; its bytes must not change
    for i in range(len(out1) - 1):  # all but the previously-marked last message
        assert canon(out2[i]) == canon(out1[i]), f"prefix instability at message {i}"
    # the previously-marked block: identical except the (moved) marker key
    prev = {k: v for k, v in out1[-1]["content"][0].items() if k != "cache_control"}
    now = {k: v for k, v in out2[len(out1) - 1]["content"][0].items() if k != "cache_control"}
    assert canon(prev) == canon(now), "previously-marked block changed bytes after marker moved"


def test_default_skip_if_marked_flips_bytes(cache_stable_client):
    """Documents the bust the flag fixes: without compress_marked_blocks the
    marked block is untouched while marked, compressed once the marker moves."""
    out1 = compress(cache_stable_client, _marked_turns(3))["messages"]
    assert out1[-1]["content"][0]["content"] == _marked_turns(3)[-1]["content"][0]["content"], (
        "default: marked block stays uncompressed"
    )
    out2 = compress(cache_stable_client, _marked_turns(4))["messages"]
    prev = {k: v for k, v in out1[-1]["content"][0].items() if k != "cache_control"}
    now = {k: v for k, v in out2[len(out1) - 1]["content"][0].items() if k != "cache_control"}
    assert canon(prev) != canon(now), (
        "expected the one-turn flip under default config (bytes change when marker moves)"
    )
