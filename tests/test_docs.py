from pathlib import Path

import pytest

from kvcalc.cli import main


ROOT = Path(__file__).resolve().parents[1]


def test_readme_is_an_offline_cli_getting_started_guide() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for required in (
        "不需要 LLM",
        "离线",
        "python -m venv .venv",
        "pip install -e '.[dev]'",
        "pip install -e '.[web]'",
        "kvcalc presets list",
        "kvcalc kv",
        "kvcalc comm",
        "kvcalc analyze",
        "--model manual",
        "--format json",
        "--format markdown",
        "kvcalc-web",
        "Bytes",
        "KiB",
        "GiB",
        "EXACT",
        "LOWER_BOUND",
        "ESTIMATE",
        "131072",
        "128 KiB",
        "pytest",
    ):
        assert required in readme


def test_interview_handbook_has_fixed_topic_structure_and_golden_examples() -> None:
    handbook = (ROOT / "docs" / "interview-handbook.md").read_text(encoding="utf-8")
    for heading in (
        "## 先回答五个核心困惑",
        "## Topic 1: KV Cache",
        "## Topic 2: Attention families",
        "## Topic 3: Placement, paging, and capacity",
        "## Topic 4: Collectives and parallel communication",
        "## Topic 5: Topology and time",
        "## Topic 6: Universal workflow and exceptions",
        "## 面试题库",
        "Plain motivation",
        "ASCII formula",
        "Derivation",
        "Calculator command",
        "Worked example",
        "Engineering meaning",
        "Common wrong answer",
        "Follow-up questions + answer points",
        "Boundaries",
        "32*2*8*128*2 = 131072 B = 128 KiB/token",
        "8192*131072 = 1073741824 B = 1 GiB/request",
        "32*1 GiB = 32 GiB cluster",
        "TP=8",
        "G-1",
        "ceil(length/block_size)*block_size",
        "ring allreduce",
        "448 KiB",
        "28 MiB/rank/decode step",
        "sliding-window",
        "speculative",
        "hybrid SSM",
    ):
        assert heading in handbook


@pytest.mark.parametrize("command", ["kv", "comm", "analyze"])
def test_handbook_representative_commands_are_supported(capsys, command: str) -> None:
    assert main([
        command, "--model", "llama-3.1-8b", "--batch", "1", "--prompt", "8192",
        "--tp", "8", "--format", "markdown",
    ]) == 0
    assert "Formula" in capsys.readouterr().out
