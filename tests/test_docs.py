from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

from kvcalc.cli import main


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
ENGINEERING_GUIDE = ROOT / "docs" / "engineering-guide.md"

COMMAND_EXPECTATIONS = {
    "kvcalc presets list": {
        "contains": ("llama-3.1-8b", "qwen2.5-7b", "deepseek-v3"),
    },
    "kvcalc presets show llama-3.1-8b --format json": {
        "json_values": {
            "num_layers": 32,
            "attention.num_kv_heads": 8,
            "head_dim": 128,
        },
    },
    "kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192 --format json": {
        "steps": {
            "kv.logical_bytes_per_token": (131072, "bytes", "exact"),
            "kv.request.0.total_logical_bytes": (1073741824, "bytes", "exact"),
        },
    },
    "kvcalc kv --model manual --name manual-mha --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 4 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json": {
        "steps": {"kv.logical_bytes_per_token": (2048, "bytes", "exact")},
    },
    "kvcalc kv --model manual --name manual-gqa --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 2 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json": {
        "steps": {"kv.logical_bytes_per_token": (1024, "bytes", "exact")},
    },
    "kvcalc kv --model manual --name manual-mqa --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 1 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json": {
        "steps": {"kv.logical_bytes_per_token": (512, "bytes", "exact")},
    },
    "kvcalc kv --model deepseek-v3 --mla-cache-mode absorbed --batch 1 --prompt 1 --format json": {
        "steps": {"kv.logical_bytes_per_token": (70272, "bytes", "exact")},
    },
    "kvcalc kv --model deepseek-v3 --mla-cache-mode naive --batch 1 --prompt 1 --format json": {
        "steps": {"kv.logical_bytes_per_token": (4997120, "bytes", "exact")},
    },
    "kvcalc kv --model manual --name manual-mla --layers 61 --hidden-size 7168 --query-heads 128 --attention mla --kv-lora-rank 512 --qk-nope-head-dim 128 --qk-rope-head-dim 64 --v-head-dim 128 --mla-cache-mode absorbed --kv-dtype bf16 --batch 1 --prompt 1 --format json": {
        "steps": {"kv.logical_bytes_per_token": (70272, "bytes", "exact")},
    },
    "kvcalc kv --model llama-3.1-8b --batch 1 --prompt 17 --block-size 16 --kv-budget-bytes 8388608 --format json": {
        "steps": {
            "kv.request.0.allocated_physical_bytes": (4194304, "bytes", "exact"),
            "kv.worst_gpu.budget_bytes": (8388608, "bytes", "exact"),
        },
    },
    "kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --format json": {
        "steps": {
            "communication.tp.cluster_injected_bytes": (7340032, "bytes", "exact"),
            "communication.tp.worst_or_payload_bytes": (917504, "bytes", "exact"),
        },
    },
    "kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --nodes 2 --gpus-per-node 4 --format json": {
        "steps": {
            "topology.aggregate.intra_bytes": (5505024, "bytes", "exact"),
            "topology.aggregate.inter_bytes": (1835008, "bytes", "exact"),
            "time.total.estimate_seconds": ("0.0027109376", "seconds", "estimate"),
        },
    },
    "kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json": {
        "json_values": {"focus": "analyze"},
        "steps": {
            "kv.logical_bytes_per_token": (131072, "bytes", "exact"),
            "communication.tp.cluster_injected_bytes": (16777216, "bytes", "exact"),
        },
    },
}

SETUP_COMMANDS = {
    "git clone https://github.com/ywgrit/llm-inference-calculator.git",
    "cd llm-inference-calculator",
    "python3.11 -m venv .venv",
    ". .venv/bin/activate",
    "python -m pip install -e '.[dev,web]'",
    "pytest -q",
    "kvcalc-web",
}

SCENARIO_HEADINGS = (
    "场景 1：查看模型预设",
    "场景 2：手工输入 MHA",
    "场景 3：手工输入 GQA",
    "场景 4：手工输入 MQA",
    "场景 5：计算 absorbed MLA",
    "场景 6：计算 naive MLA",
    "场景 7：计算分页和显存预算",
    "场景 8：计算 TP 通信量",
    "场景 9：计算跨节点通信和时间",
    "场景 10：生成完整 analyze 报告",
    "场景 11：使用 JSON 做自动化",
    "场景 12：使用 Web UI",
)


def _prohibited_terms() -> tuple[str, str]:
    return (
        "".join(chr(code) for code in (0x9762, 0x8BD5)),
        "".join(chr(code) for code in (105, 110, 116, 101, 114, 118, 105, 101, 119)),
    )


def _tracked_paths(*patterns: str) -> tuple[Path, ...]:
    command = ["git", "-C", str(ROOT), "ls-files", "-z"]
    if patterns:
        command.extend(("--", *patterns))
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return tuple(ROOT / item.decode() for item in raw.split(b"\0") if item)


def _public_documents() -> tuple[Path, ...]:
    return tuple(path for path in (README, ENGINEERING_GUIDE) if path.exists())


def _shell_blocks(path: Path) -> tuple[str, ...]:
    text = path.read_text(encoding="utf-8")
    return tuple(
        match.group(1)
        for match in re.finditer(r"```(?:sh|bash|console)\s*\n(.*?)```", text, re.DOTALL)
    )


def _logical_shell_commands(path: Path) -> tuple[str, ...]:
    commands: list[str] = []
    for block in _shell_blocks(path):
        pending = ""
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("$ "):
                line = line[2:]
            if line.endswith("\\"):
                pending += line[:-1].rstrip() + " "
                continue
            command = (pending + line).strip()
            pending = ""
            commands.append(" ".join(command.split()))
        assert not pending, f"unfinished shell continuation in {path}"
    return tuple(commands)


def _nested_value(value, dotted_path: str):
    for part in dotted_path.split("."):
        value = value[part]
    return value


def test_tracked_tree_has_no_prohibited_positioning() -> None:
    violations: list[str] = []
    terms = tuple(term.casefold() for term in _prohibited_terms())
    for path in _tracked_paths():
        relative = path.relative_to(ROOT).as_posix()
        if any(term in relative.casefold() for term in terms):
            violations.append(f"path: {relative}")
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if any(term in text.casefold() for term in terms):
            violations.append(f"content: {relative}")
    assert not violations, "\n".join(violations)


def test_readme_is_a_complete_concrete_operating_guide() -> None:
    readme = README.read_text(encoding="utf-8")
    required = (
        "## 运行要求与安装",
        "## 两分钟完成第一次计算",
        "## 内置模型预设",
        "## 逐场景使用说明",
        "## 参数参考",
        "## 公式与单位",
        "## 如何读取结果",
        "## 常见错误与处理",
        "## 计算边界",
        "## 验证程序",
        "## 项目结构",
        "不需要 LLM",
        "运行时不访问网络",
        "https://github.com/ywgrit/llm-inference-calculator.git",
        "python3.11 -m venv .venv",
        "EXACT",
        "LOWER_BOUND",
        "ESTIMATE",
    )
    for marker in (*required, *SCENARIO_HEADINGS):
        assert marker in readme, marker
    for heading in SCENARIO_HEADINGS[:-1]:
        section = readme.split(f"### {heading}", 1)[1].split("\n### ", 1)[0]
        for label in ("要回答的问题", "运行命令", "关键结果", "如何解释"):
            assert label in section, f"{heading} missing {label}"


def test_engineering_guide_keeps_the_technical_topic_structure() -> None:
    assert ENGINEERING_GUIDE.exists()
    assert not tuple((ROOT / "docs").glob("*handbook.md"))
    guide = ENGINEERING_GUIDE.read_text(encoding="utf-8")
    for heading in (
        "## Topic 1: KV Cache",
        "## Topic 2: Attention families",
        "## Topic 3: Placement, paging, and capacity",
        "## Topic 4: Collectives and parallel communication",
        "## Topic 5: Topology and time",
        "## Topic 6: Universal workflow and exceptions",
        "## 工程验证清单",
    ):
        assert heading in guide


def test_public_shell_commands_are_all_manifested() -> None:
    commands = {
        command
        for path in _public_documents()
        for command in _logical_shell_commands(path)
    }
    calculator = {command for command in commands if command.startswith("kvcalc ")}
    setup = commands - calculator
    assert calculator == set(COMMAND_EXPECTATIONS)
    assert setup == SETUP_COMMANDS


def test_public_shell_blocks_have_valid_bash_syntax() -> None:
    for path in _public_documents():
        for block in _shell_blocks(path):
            normalized = "\n".join(
                line[2:] if line.startswith("$ ") else line
                for line in block.splitlines()
            )
            completed = subprocess.run(
                ["bash", "-n"], input=normalized, text=True, capture_output=True
            )
            assert completed.returncode == 0, f"{path}: {completed.stderr}"


@pytest.mark.parametrize("command", COMMAND_EXPECTATIONS)
def test_documented_calculator_command_golden_values(capsys, command: str) -> None:
    expectation = COMMAND_EXPECTATIONS[command]
    argv = shlex.split(command)[1:]
    assert main(argv) == 0
    output = capsys.readouterr().out
    for expected in expectation.get("contains", ()):
        assert expected in output
    if "json_values" not in expectation and "steps" not in expectation:
        return
    decoded = json.loads(output)
    for dotted_path, expected in expectation.get("json_values", {}).items():
        assert _nested_value(decoded, dotted_path) == expected
    step_map = {step["id"]: step["metric"] for step in decoded.get("steps", ())}
    for step_id, expected in expectation.get("steps", {}).items():
        metric = step_map[step_id]
        assert (metric["value"], metric["unit"], metric["result_class"]) == expected


def _local_markdown_targets(path: Path) -> tuple[str, ...]:
    text = path.read_text(encoding="utf-8")
    targets: list[str] = []
    for match in re.finditer(
        r"!?\[[^\]]*\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+['\"(][^)]*)?\)",
        text,
    ):
        targets.append(match.group(1) or match.group(2))
    for match in re.finditer(
        r"^\s*\[[^\]]+\]:\s*(?:<([^>]+)>|([^\s]+))", text, re.MULTILINE
    ):
        targets.append(match.group(1) or match.group(2))
    return tuple(targets)


def test_all_local_markdown_links_resolve() -> None:
    failures: list[str] = []
    for path in _tracked_paths("*.md", "**/*.md"):
        for original in _local_markdown_targets(path):
            target = unquote(original.split("#", 1)[0])
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = Path(target) if Path(target).is_absolute() else path.parent / target
            if not resolved.exists():
                failures.append(f"{path.relative_to(ROOT)} -> {original}")
    assert not failures, "\n".join(failures)
