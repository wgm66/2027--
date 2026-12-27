"""Rattle host-kernel equivalence tests (optional, not part of the default offline gate).

需要在环境变量 RATTLE_BIN 指向已编译的 Rattle kernel 可执行文件时运行，否则整组跳过。
编译产物由 rattle/reliability_kernel 的 `cargo rattle build` 产生；见 docs/rattle_adoption.md。
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

RATTLE_BIN = os.environ.get("RATTLE_BIN", "")

requires_rattle = pytest.mark.skipif(not RATTLE_BIN, reason="RATTLE_BIN not set (optional Rattle kernel check)")


def py_backoff(attempt: int, limit: int) -> int:
    delay = 1
    for _ in range(attempt):
        if delay < limit:
            delay = delay * 2
            if delay > limit:
                delay = limit
        else:
            delay = limit
    return min(delay, limit)


def py_remaining(budget: int, cost: int) -> int:
    return 0 if cost >= budget else budget - cost


def run_kernel():
    return subprocess.run(
        [RATTLE_BIN, sys.executable], capture_output=True, text=True, timeout=15, encoding="utf-8", errors="replace"
    )


@requires_rattle
def test_backoff_remaining_match_python_reference():
    proc = run_kernel()
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    count = 0
    for m in re.finditer(r"backoff (\d+) (\d+) -> (\d+)", out):
        a, lim, got = map(int, m.groups())
        assert got == py_backoff(a, lim), f"mismatch for ({a},{lim})"
        count += 1
    assert count >= 4
    m = re.search(r"remaining (\d+) (\d+) -> (\d+)", out)
    assert m and int(m.group(3)) == py_remaining(int(m.group(1)), int(m.group(2)))
    assert "spawned Ok(ExitStatus(ExitStatus(0)))" in out
