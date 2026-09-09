"""Every backend must satisfy the `Backend` protocol Registry programs against.

DemoBackend, TensorRTBackend, DiffusersBackend and FluxTensorRTBackend are selected
at startup from
the environment, so a signature that drifted on one of them would not surface
until a request hit that plane -- on a GPU, in production, which is the one
place this repo cannot test. These assertions are structural and need neither a
GPU nor torch: all three classes lazy-import their heavy dependencies inside
`generate`, so they construct fine on CPU.

Runs in CI because conftest forces STUDIO_DEMO.
"""

import inspect

import pytest

from flux_pipelines import FluxTensorRTBackend
from pipelines import Backend, DemoBackend, DiffusersBackend, TensorRTBackend

BACKENDS = [DemoBackend, TensorRTBackend, DiffusersBackend, FluxTensorRTBackend]

# The members Registry actually reaches for: `plane` in main.py's health and
# root routes, `generate` in Registry.run, `is_resident` for cold/warm.
PROTOCOL_METHODS = ["is_resident", "generate"]


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.__name__)
def test_declares_a_plane_name(backend):
    assert isinstance(backend.plane, str) and backend.plane


def test_plane_names_are_distinct():
    """`plane` is what /healthz reports and what the benchmarks label runs with,
    so two backends answering the same name would make results unattributable."""
    planes = [b.plane for b in BACKENDS]
    assert len(set(planes)) == len(planes), planes


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.__name__)
@pytest.mark.parametrize("name", PROTOCOL_METHODS)
def test_method_signature_matches_the_protocol(backend, name):
    assert callable(getattr(backend, name, None)), f"{backend.__name__} is missing {name}"
    got = inspect.signature(getattr(backend, name))
    want = inspect.signature(getattr(Backend, name))
    assert list(got.parameters) == list(want.parameters), (
        f"{backend.__name__}.{name}{got} does not match Backend.{name}{want}"
    )


def test_demo_backend_returns_the_declared_genoutput_fields():
    """The one backend runnable without a GPU, so the only place the return
    contract itself (not just its shape) can be checked here."""
    from dataclasses import fields

    from pipelines import GenOutput, Registry
    from schemas import GenerationParams

    registry = Registry()
    variant = registry.variants()[0]
    params = GenerationParams(prompt="contract", variant_id=variant.id, steps=1,
                              seed=1, width=256, height=256)
    out = registry.backend.generate(variant, registry._serving[variant.id], params, lambda e: None)

    assert isinstance(out, GenOutput)
    for field in fields(GenOutput):
        assert getattr(out, field.name) is not None, field.name
