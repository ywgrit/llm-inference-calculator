from __future__ import annotations

import importlib
import inspect
import sys


def test_web_module_import_has_no_streamlit_or_server_side_effect(monkeypatch) -> None:
    sys.modules.pop("kvcalc.web", None)
    monkeypatch.setitem(sys.modules, "streamlit", None)

    web = importlib.import_module("kvcalc.web")

    assert callable(web.main)
    assert callable(web.launch)
    assert "streamlit" not in web.__dict__


def test_build_report_delegates_to_core_analyze(monkeypatch) -> None:
    from kvcalc import web

    captured: dict[str, object] = {}
    marker = object()

    def fake_analyze(model, workload, parallel, topology):
        captured.update(model=model, workload=workload, parallel=parallel, topology=topology)
        return marker

    monkeypatch.setattr(web, "analyze", fake_analyze)

    result = web.build_report(
        model_id="deepseek-v3",
        hardware_id="h100-sxm-ndr400",
        batch=2,
        prompt=128,
        generate=32,
        block_size=16,
        tp=2,
        pp=1,
        ep=2,
        cp=1,
        replicas=1,
        cache_mode="naive",
        nodes=2,
    )

    assert result is marker
    assert captured["model"].name == "deepseek-v3"
    assert captured["model"].attention.cache_mode == "naive"
    assert captured["workload"].batch == 2
    assert captured["parallel"].tp == 2
    assert captured["topology"].nodes == 2


def test_launch_uses_headless_mode_without_first_run_prompt(monkeypatch) -> None:
    from kvcalc import web

    captured: dict[str, object] = {}

    class Completed:
        returncode = 0

    def fake_run(argv, *, check):
        captured.update(argv=argv, check=check)
        return Completed()

    monkeypatch.setattr(web.subprocess, "run", fake_run)

    assert web.launch() == 0
    assert "--server.headless=true" in captured["argv"]
    assert "--browser.gatherUsageStats=false" in captured["argv"]
    assert captured["check"] is False


def test_web_uses_neutral_calculation_detail_wording() -> None:
    from kvcalc import web

    main_source = inspect.getsource(web.main)
    steps_source = inspect.getsource(web._show_steps)
    assert "计算详解" in main_source
    assert "验证问题" in steps_source
    for term in (
        "".join(chr(code) for code in (0x9762, 0x8BD5)),
        "".join(chr(code) for code in (105, 110, 116, 101, 114, 118, 105, 101, 119)),
    ):
        assert term.casefold() not in (main_source + steps_source).casefold()
