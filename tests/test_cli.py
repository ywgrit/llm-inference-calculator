from __future__ import annotations

import json

import pytest

from kvcalc.cli import main
from kvcalc.cli import build_parser


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    assert main(argv) == 0
    return capsys.readouterr().out


def test_analyze_help_describes_an_auditable_engineering_report() -> None:
    assert "combined auditable engineering report" in build_parser().format_help()


@pytest.mark.parametrize("fmt", ["table", "json", "markdown"])
def test_presets_list_supports_kinds_and_formats(capsys, fmt: str) -> None:
    output = _run(capsys, ["presets", "list", "--kind", "models", "--format", fmt])
    assert "llama-3.1-8b" in output
    assert "h100-sxm-ndr400" not in output
    if fmt == "json":
        assert json.loads(output)["models"][0]


def test_presets_show_finds_model_and_deployment(capsys) -> None:
    model = _run(capsys, ["presets", "show", "llama-3.1-8b", "--format", "json"])
    assert json.loads(model)["name"] == "llama-3.1-8b"
    deployment = _run(capsys, ["presets", "show", "h100-sxm-ndr400", "--format", "json"])
    assert json.loads(deployment)["selected_ids"]["deployment"] == "h100-sxm-ndr400"


@pytest.mark.parametrize("command", ["kv", "comm", "analyze"])
@pytest.mark.parametrize("fmt", ["table", "json", "markdown"])
def test_analysis_commands_run_all_formats(capsys, command: str, fmt: str) -> None:
    output = _run(
        capsys,
        [command, "--model", "llama-3.1-8b", "--batch", "1", "--prompt", "16", "--tp", "2", "--format", fmt],
    )
    if fmt == "json":
        decoded = json.loads(output)
        assert decoded["focus"] == command
        assert decoded["steps"]
    else:
        assert "Formula" in output


def test_kv_llama_golden_is_explicit(capsys) -> None:
    output = _run(capsys, ["kv", "--model", "llama-3.1-8b", "--batch", "1", "--prompt", "8192"])
    assert "131072 bytes (128 KiB)" in output
    assert "1073741824 bytes (1 GiB)" in output


def test_explicit_preset_model_overrides_are_applied(capsys) -> None:
    output = _run(
        capsys,
        [
            "kv",
            "--model",
            "llama-3.1-8b",
            "--kv-dtype",
            "fp8",
            "--layers",
            "16",
            "--batch",
            "1",
            "--prompt",
            "1",
            "--format",
            "json",
        ],
    )
    decoded = json.loads(output)
    assert decoded["inputs"]["model"]["kv_dtype"] == "fp8"
    assert decoded["inputs"]["model"]["num_layers"] == 16
    assert decoded["steps"][0]["metric"]["value"] == 32768


def test_manual_standard_and_mla_models(capsys) -> None:
    standard = _run(
        capsys,
        [
            "kv", "--model", "manual", "--layers", "32", "--hidden-size", "4096",
            "--query-heads", "32", "--kv-heads", "8", "--batch", "1", "--prompt", "1",
            "--format", "json",
        ],
    )
    assert json.loads(standard)["inputs"]["model"]["attention"]["num_kv_heads"] == 8

    mla = _run(
        capsys,
        [
            "kv", "--model", "manual", "--name", "manual-mla", "--layers", "61",
            "--hidden-size", "7168", "--query-heads", "128", "--attention", "mla",
            "--kv-lora-rank", "512", "--qk-nope-head-dim", "128", "--qk-rope-head-dim", "64",
            "--v-head-dim", "128", "--mla-cache-mode", "absorbed", "--batch", "1", "--prompt", "1",
            "--format", "json",
        ],
    )
    decoded = json.loads(mla)
    assert decoded["inputs"]["model"]["name"] == "manual-mla"
    assert decoded["inputs"]["model"]["attention"]["cache_mode"] == "absorbed"


def test_deepseek_cache_override_topology_overrides_and_pd(capsys) -> None:
    output = _run(
        capsys,
        [
            "analyze", "--model", "deepseek-v3", "--mla-cache-mode", "naive",
            "--batch", "1", "--prompt", "16", "--nodes", "2", "--gpus-per-node", "8",
            "--efficiency", "0.75", "--pd-source-nodes", "0", "--pd-destination-nodes", "1",
            "--pd-payload-mode", "allocated", "--format", "json",
        ],
    )
    decoded = json.loads(output)
    assert decoded["inputs"]["deployment"]["override_pairs"]["nodes"] == 2
    assert decoded["inputs"]["deployment"]["override_pairs"]["efficiency"] == "0.75"
    assert decoded["inputs"]["topology"]["pd"]["source_nodes"] == [0]
    assert any(step["id"].startswith("communication.pd.") for step in decoded["steps"])


@pytest.mark.parametrize(
    "argv, message",
    [
        (["kv", "--model", "manual", "--batch", "1", "--prompt", "1"], "--layers"),
        (["kv", "--model", "manual", "--layers", "1", "--hidden-size", "4", "--query-heads", "1", "--batch", "1", "--prompt", "1"], "--kv-heads"),
        (["kv", "--model", "missing", "--batch", "1", "--prompt", "1"], "available IDs"),
        (["comm", "--model", "llama-3.1-8b", "--batch", "1", "--prompt", "1", "--tp", "16"], "required_gpus"),
    ],
)
def test_invalid_inputs_exit_two_with_actionable_message(capsys, argv: list[str], message: str) -> None:
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == 2
    assert message in capsys.readouterr().err
