"""Registry serves more than one catalog, and dispatches by architecture.

A catalog file is one base model, so a second architecture is a second file. The
risk in that change is entirely on the SDXL side: `config.CATALOGS` defaults to
variants.yaml alone, and these assertions exist to prove a single-catalog deploy
is unchanged, then that a FLUX catalog loads alongside it without either polluting
the other.

Runs in CI: conftest forces STUDIO_DEMO, so no GPU, no torch, no engines.
"""

from pathlib import Path

import pytest

import config
from pipelines import Registry

FLUX_CATALOG = Path(__file__).resolve().parents[1] / "flux.yaml"
SDXL_CATALOG = Path(__file__).resolve().parents[1] / "variants.yaml"


def test_default_is_a_single_sdxl_catalog():
    """The behaviour every existing deploy depends on."""
    assert config.CATALOGS == [config.VARIANTS_FILE], config.CATALOGS
    registry = Registry()
    assert registry.variants(), "the default catalog should not be empty"
    assert all(registry._serving[v.id].architecture == "sdxl" for v in registry.variants())


def test_flux_catalog_declares_its_architecture_and_defaults_hold():
    """A catalog without `architecture:` is sdxl; flux.yaml says otherwise."""
    import yaml

    sdxl = yaml.safe_load(SDXL_CATALOG.read_text())
    flux = yaml.safe_load(FLUX_CATALOG.read_text())
    assert "architecture" not in sdxl, "variants.yaml should rely on the sdxl default"
    assert flux["architecture"] == "flux"
    assert flux["base_model"].endswith("FLUX.1-schnell"), flux["base_model"]


def test_serving_both_catalogs(monkeypatch):
    monkeypatch.setattr(config, "CATALOGS", [SDXL_CATALOG, FLUX_CATALOG])
    registry = Registry()

    ids = {v.id for v in registry.variants()}
    assert {"fp16-base", "int8-base"} <= ids, "SDXL variants missing"
    assert {"bf16-schnell", "fp8-schnell"} <= ids, "FLUX variants missing"

    # Each variant is tagged with the plane that serves it.
    assert registry._serving["fp16-base"].architecture == "sdxl"
    assert registry._serving["bf16-schnell"].architecture == "flux"

    # Per-catalog base_label, not one global one.
    by_id = {v.id: v for v in registry.variants()}
    assert by_id["fp16-base"].base != by_id["bf16-schnell"].base
    assert "FLUX" in by_id["bf16-schnell"].base


def test_flux_variants_declare_bf16_and_four_steps():
    """BF16 must be a legal Precision, or GET /variants 500s on response validation."""
    import yaml

    for raw in yaml.safe_load(FLUX_CATALOG.read_text())["variants"]:
        assert raw["precision"] in ("BF16", "FP8"), raw["precision"]
        assert raw["registry"]["defaultSteps"] == 4, "schnell is a 4-step model"


def test_duplicate_ids_across_catalogs_are_rejected(monkeypatch):
    """Ids address engine directories, so a collision would serve the wrong bundle."""
    monkeypatch.setattr(config, "CATALOGS", [SDXL_CATALOG, SDXL_CATALOG])
    with pytest.raises(ValueError, match="duplicate variant id"):
        Registry()


def test_explicit_variants_file_still_overrides(monkeypatch):
    """Registry(path) is used by tests and scripts and must ignore CATALOGS."""
    monkeypatch.setattr(config, "CATALOGS", [SDXL_CATALOG, FLUX_CATALOG])
    registry = Registry(variants_file=FLUX_CATALOG)
    assert {v.id for v in registry.variants()} == {"bf16-schnell", "fp8-schnell"}
