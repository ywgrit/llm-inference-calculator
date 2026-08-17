import pytest

from kvcalc.domain import ConfigError
from kvcalc.explain.catalog import CATALOG, ExplanationEntry, lookup


def test_catalog_is_deterministic_and_teaching_complete():
    assert "kv.standard.formula" in CATALOG
    assert "tp.ring.volume" in CATALOG
    assert "estimate.not_benchmark" in CATALOG
    assert tuple(CATALOG) == tuple(sorted(CATALOG))
    for stable_id, entry in CATALOG.items():
        assert isinstance(entry, ExplanationEntry)
        assert entry.id == stable_id
        assert entry.chinese_explanation
        assert entry.english_term
        assert entry.follow_up_question
        assert entry.answer_points
        assert entry.boundaries
        assert entry.provenance


def test_unknown_catalog_id_is_actionable():
    with pytest.raises(ConfigError, match="Unknown explanation id.*Available ids"):
        lookup("unknown.formula")
