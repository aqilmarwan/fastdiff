#!/usr/bin/env python3
"""Video engine shape arithmetic. Pure, no torch, no GPU, no checkpoint.

The point of these tests is that Phase 4's shape decisions are checkable before
a GPU is touched. Two of them are worth more than the rest:

  * the specs reproduce the token counts the *instrumented* Phase 2 run reported,
    111,600 and 75,600, from config values alone. Those numbers came out of a
    running pipeline on an H200; if the arithmetic here agrees, the engine will
    be built at the shape the reference was measured at, and if it disagreed the
    FP8 comparison would be against a different model.
  * the quadratic argument that decided section 8.1 is asserted rather than
    asserted-in-prose, including the part that cuts the other way: the same test
    that forces frames to be static permits text to be dynamic.

Run:  python pipelines/tests/test_video_engines.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video_engines import (  # noqa: E402
    HUNYUAN_15_720P,
    WAN22_A14B,
    attention_cost_ratio,
    latent_shape,
    text_dynamic_shapes,
    video_profiles,
    write_dims,
)

# The locked envelope from decision 4, per model, with each model's own fps.
ENVELOPE = {"hunyuan": (720, 1280, 121), "wan": (720, 1280, 81)}


def test_specs_reproduce_the_measured_token_counts():
    """Phase 2 measured these on an H200. The configs must predict them exactly."""
    for spec, key, expected in ((HUNYUAN_15_720P, "hunyuan", 111_600),
                                (WAN22_A14B, "wan", 75_600)):
        h, w, f = ENVELOPE[key]
        shape = latent_shape(spec, h, w, f)
        assert shape["tokens"] == expected, (
            f"FAIL: {spec.name} predicts {shape['tokens']:,} tokens, the "
            f"instrumented Phase 2 run measured {expected:,}"
        )
        print(f"[vid]   OK {spec.name}: {f}f -> {shape['latent_frames']} latent "
              f"frames -> {shape['tokens']:,} tokens, as measured")


def test_latent_geometry_not_just_the_token_count():
    """The token count alone cannot catch a wrong latent geometry, and did not.

    The first draft of these specs gave Hunyuan an 8x VAE with a 2x2 patch
    instead of its real 16x VAE with no patch. 8*2 == 16*1, so the token count
    came out at exactly the measured 111,600 and every test passed - while every
    shape in dims.json was wrong, and an engine built from it would have bound a
    [1,32,31,90,160] input to a model expecting [1,65,31,45,80]. So the geometry
    is pinned here directly, from the Phase 0 config reads.
    """
    h, w, f = ENVELOPE["hunyuan"]
    shape = latent_shape(HUNYUAN_15_720P, h, w, f)
    assert shape["latent"] == [1, 65, 31, 45, 80], \
        f"FAIL: Hunyuan binds {shape['latent']}, config says [1, 65, 31, 45, 80]"
    # 65 is not the VAE's 32: the pipeline concatenates cond latents and a mask.
    assert shape["vae_latent"] == [1, 32, 31, 45, 80]
    assert HUNYUAN_15_720P.latent_channels == 65 \
        and HUNYUAN_15_720P.vae_latent_channels == 32, \
        "FAIL: an engine built for the VAE's 32 channels renders, wrongly"

    shape = latent_shape(WAN22_A14B, *ENVELOPE["wan"][:2], ENVELOPE["wan"][2])
    assert shape["latent"] == [1, 16, 21, 90, 160], \
        f"FAIL: Wan binds {shape['latent']}"
    print("[vid]   OK Hunyuan binds [1,65,31,45,80] (16x VAE, no patch) and "
          "Wan [1,16,21,90,160] (8x VAE, 2x2 patch)")


def test_neutralised_inputs_are_required_and_deliberately_unbound():
    """encoder_attention_mask is a *required* argument the engine does not bind.

    That is unusual enough to be stated rather than discovered. It is sound only
    because the text is trimmed to its real length, which makes the mask
    all-ones and therefore equivalent to no mask - the structural form of the
    2.00x Phase 3 measured.
    """
    assert "encoder_attention_mask" in HUNYUAN_15_720P.neutralised_inputs
    bound = set(HUNYUAN_15_720P.transformer_inputs)
    assert not bound & set(HUNYUAN_15_720P.neutralised_inputs), \
        "FAIL: an input cannot be both bound and neutralised"
    # Wan has no mask to neutralise: its text is in cross-attention.
    assert WAN22_A14B.neutralised_inputs == ()
    print("[vid]   OK the masks are required by forward and unbound by the graph")


def test_hunyuan_joint_sequence_matches_the_mask_phase_2_found():
    """The 12.45 GB mask was [1,1,113585,113585]: 111,600 latents + 1,985 text."""
    h, w, f = ENVELOPE["hunyuan"]
    shape = latent_shape(HUNYUAN_15_720P, h, w, f)
    shipped = shape["tokens"] + HUNYUAN_15_720P.text_len_padded
    assert shipped == 113_585, \
        f"FAIL: shipped joint sequence {shipped:,}, Phase 2 measured 113,585"
    # And the whole point of Phase 3: the trim removes text, never latents.
    assert shape["joint_sequence"] < shipped, "FAIL: the trim must shorten the sequence"
    print(f"[vid]   OK shipped joint sequence {shipped:,} = 113,585, trimmed to "
          f"{shape['joint_sequence']:,}")


def test_frames_axis_is_quadratic_and_text_axis_is_not():
    """Section 8.1's reasoning, as an assertion. Both halves of it."""
    h, w, _ = ENVELOPE["hunyuan"]
    # Frames: a 1-to-121 profile spans a factor of hundreds in attention work.
    wide = attention_cost_ratio(HUNYUAN_15_720P, h, w, frames=121, reference_frames=1)
    assert wide > 500, f"FAIL: a 1-to-121 frame profile only spans {wide:.0f}x"

    # Text: the same measure over the whole text range barely moves.
    tokens = latent_shape(HUNYUAN_15_720P, h, w, 121)["tokens"]
    narrow = ((tokens + HUNYUAN_15_720P.text_len_max) / (tokens + 19)) ** 2
    assert narrow < 1.02, \
        f"FAIL: a dynamic text axis would cost {100 * (narrow - 1):.1f}%, not free"
    print(f"[vid]   OK frames span {wide:.0f}x so they are pinned; text spans "
          f"{100 * (narrow - 1):.2f}% so it is dynamic")


def test_frame_count_off_the_lattice_raises_with_the_nearest_valid_ones():
    """A frame count that is not k*4+1 lets the VAE's padding pick the shape."""
    h, w, _ = ENVELOPE["wan"]
    try:
        latent_shape(WAN22_A14B, h, w, 80)
    except ValueError as exc:
        assert "77" in str(exc) and "81" in str(exc), \
            f"FAIL: the error must name the nearest valid counts, got: {exc}"
        print("[vid]   OK 80 frames raises and offers 77 or 81")
    else:
        raise AssertionError("FAIL: 80 frames must not silently become 21 latent frames")


def test_odd_resolution_raises_rather_than_rounding():
    try:
        latent_shape(WAN22_A14B, 721, 1280, 81)
    except ValueError as exc:
        assert "721" in str(exc), f"FAIL: unhelpful error {exc}"
        print("[vid]   OK a height off the downsample lattice raises")
    else:
        raise AssertionError("FAIL: 721 must not round to 90 latent rows")


def test_dims_json_is_written_before_anything_and_is_readable():
    """The brief requires dims.json *before* the export, and serving reads it."""
    h, w, f = ENVELOPE["wan"]
    with tempfile.TemporaryDirectory() as tmp:
        path = write_dims(WAN22_A14B, Path(tmp), h, w, f, precision="fp8")
        dims = json.loads(path.read_text())
    assert dims["tokens"] == 75_600 and dims["precision"] == "fp8"
    assert dims["static"] is True, "FAIL: the frames axis is pinned, say so in the file"
    assert dims["experts"] == ["high_noise", "low_noise"], \
        "FAIL: dims.json must record that this variant is two plans"
    assert dims["latent"] == [1, 16, 21, 90, 160], f"FAIL: latent {dims['latent']}"
    print(f"[vid]   OK dims.json records {dims['latent']} and two experts")


def test_only_wan_is_moe():
    assert WAN22_A14B.is_moe and not HUNYUAN_15_720P.is_moe
    # The catalog needs the expert list, not a name convention, per section 8.2.
    assert len(WAN22_A14B.experts) == 2
    print("[vid]   OK Wan is two plans and one graph; Hunyuan is one of each")


def test_profiles_pin_the_latent_and_open_only_the_text():
    """The profile table is the thing that stops a -1 output shape at runtime.

    flux_engines.vae_profiles records the failure this prevents: without an
    explicit table the build helper treats every dynamic dim as a CFG batch and
    pins it to 1..2, the engine accepts a toy latent, set_input_shape fails for
    a real one, and the first generation dies allocating a negative tensor.
    """
    for spec, key in ((HUNYUAN_15_720P, "hunyuan"), (WAN22_A14B, "wan")):
        h, w, f = ENVELOPE[key]
        shape = latent_shape(spec, h, w, f)
        prof = video_profiles(spec, shape)
        assert set(prof) == set(spec.transformer_inputs), \
            f"FAIL: {spec.name} profile covers {sorted(prof)}, needs " \
            f"{sorted(spec.transformer_inputs)}"
        lo, opt, hi = prof["hidden_states"]
        assert lo == opt == hi == tuple(shape["latent"]), \
            f"FAIL: {spec.name} latent axis is not pinned: {prof['hidden_states']}"
        lo, opt, hi = prof["encoder_hidden_states"]
        assert lo[1] < opt[1] <= hi[1], \
            f"FAIL: {spec.name} text axis must be min<opt<=max, got {lo[1]},{opt[1]},{hi[1]}"
        assert lo[2] == opt[2] == hi[2] == spec.text_dim
        print(f"[vid]   OK {spec.name}: latent pinned at {opt[0]}x..., text "
              f"{prof['encoder_hidden_states'][0][1]}..{hi[1]}")


def test_dynamic_text_axis_is_built_for_both_exporters():
    """torch 2.9 deprecated dynamic_axes under dynamo; the FP8 path still needs it.

    The first export attempt died here, with a treespec error that named nothing
    useful: `dynamic_axes` under the dynamo exporter is converted to
    `dynamic_shapes` internally and the conversion fails on a wrapper with
    several positional inputs. So both forms come from one declaration, and the
    dynamo form's positional alignment is what this test is really checking -
    getting it wrong makes the *latent* axis dynamic, which is the opposite of
    section 8.1's decision and would not raise.
    """
    legacy = text_dynamic_shapes(HUNYUAN_15_720P, dynamo=False)
    assert set(legacy["dynamic_axes"]) == {"encoder_hidden_states",
                                           "encoder_hidden_states_2"}
    assert all(axes == {1: f"text_{i}"} for i, axes
               in enumerate(legacy["dynamic_axes"].values()))

    shapes = text_dynamic_shapes(HUNYUAN_15_720P, dynamo=True)["dynamic_shapes"]
    names = HUNYUAN_15_720P.transformer_inputs
    assert len(shapes) == len(names), \
        f"FAIL: {len(shapes)} dynamic entries for {len(names)} inputs"
    for name, entry in zip(names, shapes):
        if name.startswith("encoder_hidden_states"):
            assert entry is not None and set(entry) == {1}, \
                f"FAIL: {name} must be dynamic on axis 1, got {entry}"
        else:
            assert entry is None, \
                f"FAIL: {name} must be fully static, got {entry}"
    # The two streams must not share a dimension: Qwen2.5-VL and the ByT5 glyph
    # encoder have no reason to be the same length.
    dims = [next(iter(e.values())) for e in shapes if e]
    assert dims[0] is not dims[1], "FAIL: the two text streams share a Dim"
    print(f"[vid]   OK the text axis is dynamic in both exporter dialects, and "
          f"only the text axis ({len(dims)} independent dims)")


if __name__ == "__main__":
    test_specs_reproduce_the_measured_token_counts()
    test_latent_geometry_not_just_the_token_count()
    test_neutralised_inputs_are_required_and_deliberately_unbound()
    test_hunyuan_joint_sequence_matches_the_mask_phase_2_found()
    test_frames_axis_is_quadratic_and_text_axis_is_not()
    test_frame_count_off_the_lattice_raises_with_the_nearest_valid_ones()
    test_odd_resolution_raises_rather_than_rounding()
    test_dims_json_is_written_before_anything_and_is_readable()
    test_only_wan_is_moe()
    test_profiles_pin_the_latent_and_open_only_the_text()
    test_dynamic_text_axis_is_built_for_both_exporters()
    print("\nALL VIDEO ENGINE SHAPE TESTS PASSED")
