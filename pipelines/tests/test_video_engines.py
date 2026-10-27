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
    LIGHTNING_DIRS,
    LIGHTNING_REPO,
    fuse_lightning,
    weight_fingerprint,
    EnginePlacementError,
    EngineTransformer,
    demote_fp32_in_graph,
    insert_fp8_qdq,
    recover_weight_names,
    canonicalise_for_tensorrt,
    fold_split_to_sequence,
    inline_constant_nodes,
    attention_matmuls,
    check_spec_against_model,
    HUNYUAN_15_720P,
    first_matching_overload,
    graph_keep_list,
    inspect_fp8_graph,
    onnx_calibration_arrays,
    plan_size_ratio,
    WAN22_A14B,
    attention_cost_ratio,
    latent_shape,
    expected_keep_count,
    joint_text_keep,
    model_dtype,
    takes_varargs,
    trim_joint_text,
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


def test_the_1985_text_positions_are_accounted_for_stream_by_stream():
    """Phase 2 measured 1,985. Reading the forward says which streams they are.

    729 vision semantic tokens + 256 ByT5 + 1000 Qwen2.5-VL = 1,985, and the
    forward concatenates them in validity order with every masked position at
    the tail. On T2V the whole 729-token image stream is masked out, because the
    model decides the task by `torch.all(image_embeds == 0)`. That is what makes
    truncating the stream exact rather than approximate, and the arithmetic
    agreeing with an independent H200 measurement is the check that the reading
    was right.
    """
    spec = HUNYUAN_15_720P
    assert spec.image_tokens + spec.text_2_len + 1000 == spec.text_len_padded, (
        f"FAIL: {spec.image_tokens} + {spec.text_2_len} + 1000 != "
        f"{spec.text_len_padded}, so the streams do not account for what Phase "
        f"2 measured")
    # And what the trimmed graph keeps is the text streams, not the image one.
    keep = joint_text_keep(spec)
    assert keep == spec.text_len + spec.text_2_len
    assert keep < spec.text_len_padded, "FAIL: the trim must shorten the stream"
    print(f"[vid]   OK 1,985 = {spec.image_tokens} image + {spec.text_2_len} "
          f"byt5 + 1000 mllm; the T2V graph keeps {keep}")


def test_trim_reads_the_mask_position_off_the_signature():
    """A hardcoded index would blank image_rotary_emb instead. Silently."""
    import torch

    seen = {}

    class Block(torch.nn.Module):
        def forward(self, hidden_states, encoder_hidden_states, temb,
                    encoder_attention_mask, image_rotary_emb):
            seen["text"] = encoder_hidden_states.shape[1]
            seen["mask"] = encoder_attention_mask
            seen["rope"] = image_rotary_emb
            return hidden_states, encoder_hidden_states

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([Block(), Block()])

    model = Toy()
    assert trim_joint_text(model, keep=12) == 2
    rope = object()
    model.transformer_blocks[0].forward(
        torch.zeros(1, 4, 8), torch.zeros(1, 1985, 8), torch.zeros(1, 8),
        torch.ones(1, 1985), rope)
    assert seen["text"] == 12, f"FAIL: kept {seen['text']} text positions"
    assert seen["mask"] is None, "FAIL: the mask survived the trim"
    assert seen["rope"] is rope, \
        "FAIL: the trim blanked image_rotary_emb instead of the mask"
    print("[vid]   OK the trim drops the mask, keeps 12 text positions, and "
          "leaves image_rotary_emb alone")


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


def test_only_the_model_with_a_mask_needs_a_dynamic_axis():
    """The dynamic text axis exists to avoid a mask, so Wan does not need one.

    Hunyuan's text shares the self-attention sequence with the latents behind a
    [1,1,S,S] mask, which is the whole reason it needs variable-length prompts
    and therefore dynamo. Wan's text reaches the blocks through cross-attention
    at a fixed 512 umT5 positions with no joint mask, so asking for a dynamic
    axis there buys nothing and cost one export a ConversionError.
    """
    assert HUNYUAN_15_720P.neutralised_inputs and not WAN22_A14B.neutralised_inputs
    print("[vid]   OK only the masked model needs the dynamic axis")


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
        # The text axis must agree with how the graph was *traced*, which is
        # what the export decides from `neutralised_inputs`. Offering a dynamic
        # range for a statically traced input is not a loose profile - TensorRT
        # rejects the build outright, before it selects a single tactic:
        #
        #   Input tensor encoder_hidden_states has static dimensions that don't
        #   match kMIN dimensions in profile index 0. Input dimensions are
        #   [1,512,4096] but profile dimensions are [1,1,4096].
        #
        # which is exactly how Wan's first reference build died.
        lo, opt, hi = prof["encoder_hidden_states"]
        static_text = not spec.neutralised_inputs
        if static_text:
            assert lo == opt == hi, \
                f"FAIL: {spec.name} traces its text axis static, so the " \
                f"profile must pin it, got {lo[1]},{opt[1]},{hi[1]}"
            assert opt[1] == spec.text_len, \
                f"FAIL: {spec.name} pinned at {opt[1]}, traced at {spec.text_len}"
        else:
            assert lo[1] < opt[1] <= hi[1], \
                f"FAIL: {spec.name} text axis must be min<opt<=max, got " \
                f"{lo[1]},{opt[1]},{hi[1]}"
        assert lo[2] == opt[2] == hi[2] == spec.text_dim
        print(f"[vid]   OK {spec.name}: latent pinned at {opt[0]}x..., text "
              f"{'pinned at ' + str(opt[1]) if static_text else str(lo[1]) + '..' + str(hi[1])}")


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

    # _VideoWrap.forward takes *args, so torch.export sees one pytree node
    # holding a tuple and the declaration needs one more level of nesting. A
    # flat tuple here fails with "inputs has 1 elements, but dynamic_shapes has
    # 4 elements", which is what the second export attempt died on.
    nested = text_dynamic_shapes(HUNYUAN_15_720P, dynamo=True)["dynamic_shapes"]
    assert len(nested) == 1 and isinstance(nested[0], tuple), \
        f"FAIL: a *args wrapper needs ((...),), got {nested}"
    flat = text_dynamic_shapes(HUNYUAN_15_720P, dynamo=True,
                               varargs=False)["dynamic_shapes"]
    # And the nesting must follow the traced module's signature, not a default.
    # The generic wrapper is *args and the bespoke T2V graph has named inputs;
    # assuming either one produced a mismatch error, once in each direction.
    class _Varargs:
        def forward(self, *args):
            return args

    class _Named:
        def forward(self, a, b, c):
            return a

    assert takes_varargs(_Varargs()) and not takes_varargs(_Named()), \
        "FAIL: *args must be detected from the signature"

    # Compared by structure: each call mints fresh Dim objects, which are not
    # equal to each other even when they describe the same axis.
    assert len(flat) == len(nested[0]) and \
        [e is None for e in flat] == [e is None for e in nested[0]], \
        "FAIL: the nested and flat forms describe different inputs"
    shapes = nested[0]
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


def test_expected_keep_count_is_counted_not_guessed():
    """min_expected must come from the model. Guessing it was wrong on FLUX.2.

    There the value was guessed at 20 by scaling from a toy model and the real
    answer was 10, because FLUX.2 hoists modulation to shared modules and the
    count is depth-independent. Hunyuan is the opposite case - per-block
    modulation over 54 layers - so a single hardcoded number cannot serve both.
    """
    import torch

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.Module()
            self.norm1.linear = torch.nn.Linear(8, 48)
            self.attn_q = torch.nn.Linear(8, 8)

    class Toy(torch.nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = torch.nn.ModuleList(Block() for _ in range(depth))
            self.proj_out = torch.nn.Linear(8, 4)
            self.scale = torch.nn.LayerNorm(8)       # not quantisable

    keep = {"exact": ("proj_out",), "contains": ("norm1.linear",)}
    shallow, deep = expected_keep_count(Toy(2), keep), expected_keep_count(Toy(9), keep)
    assert (shallow, deep) == (3, 10), f"FAIL: counted {shallow} and {deep}"

    # A keep-list matching nothing raises here rather than at the export, where
    # it would build a valid engine that renders noise.
    try:
        expected_keep_count(Toy(2), {"contains": ("does_not_exist",)})
    except RuntimeError as exc:
        assert "renders noise" in str(exc)
        print("[vid]   OK counted 3 at depth 2 and 10 at depth 9, and a "
              "keep-list matching nothing raises")
    else:
        raise AssertionError("FAIL: a keep-list matching nothing must raise")


def test_model_dtype_counts_rather_than_taking_the_first():
    """Wan keeps six modules in fp32, and one of them iterates first.

    After loading at bf16 it holds 0.03B float32 parameters beside 14.26B bf16
    ones, so `next(parameters()).dtype` reports float32 and a dummy built from
    it dies at the first Conv3d with a message that names the symptom. Counting
    by parameter answers the question that was being asked.
    """
    import torch

    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # First in iteration order, and deliberately the minority.
            self.norm = torch.nn.Linear(4, 4).float()
            self.body = torch.nn.Linear(512, 512).bfloat16()

    model = Mixed()
    assert next(model.parameters()).dtype is torch.float32, \
        "FAIL: the fixture must reproduce the trap, not avoid it"
    assert model_dtype(model) is torch.bfloat16, \
        f"FAIL: model_dtype said {model_dtype(model)}"
    print("[vid]   OK model_dtype ignores a float32 minority that iterates first")


def test_type_promotion_picks_the_op_not_whatever_dispatched_first():
    """The rule that unblocked Wan's bf16 export, on the trace that broke it.

    diffusers writes, at transformer_wan.py:714,

        (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1))

    so reading `.device` off a FakeTensor dispatches `prim.device` *before* the
    add, and torch's `find_compatible_op_overload` asserts on `traced_ops[0]`.
    The list below is the one the diagnosis printed, in the order it printed it.

    Only Wan reaches this, and only as diffusers actually loads it: the pass runs
    on mixed-dtype nodes, and `_keep_in_fp32_modules` keeps scale_shift_table in
    fp32 under a bf16 model. A uniformly-bf16 copy of the same model exports
    clean, which is how the trigger was identified.
    """
    class _Overload:
        def __init__(self, packet, name):
            self.overloadpacket, self.name = packet, name

        def __repr__(self):
            return self.name

    add, device = "aten.add", "prim.device"
    traced = [_Overload(device, "prim.device.default"),
              _Overload(add, "aten.add.Tensor"),
              _Overload(device, "prim.device.default")]
    assert first_matching_overload(add, traced) is traced[1]
    # And the part that must not change: nothing matching is not an answer.
    assert first_matching_overload(add, traced[:1]) is None
    assert first_matching_overload(add, []) is None
    print("[ok] overload discovery skips prim.device and still refuses to guess")


def _tiny_onnx(path, weights, unnamed: bool = False):
    """An ONNX file with Hunyuan's initializer naming and nothing else.

    `m.<module>.weight` is not invented here - it is what the exported Hunyuan
    graph actually contains, read back with inspect_onnx: its largest
    initializer is `m.transformer_blocks.9.norm1.linear.weight`.
    """
    import onnx
    from onnx import TensorProto, helper

    inits, nodes = [], []
    for i, (name, dims) in enumerate(weights.items()):
        count = 1
        for d in dims:
            count *= d
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, dims,
                                        [0.0] * count))
        nodes.append(helper.make_node(
            "MatMul", ["x", name], [f"out_{i}"],
            name="" if unnamed else f"/{name.replace('.', '/')}/MatMul"))
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])],
        [helper.make_tensor_value_info(f"out_{len(weights) - 1}",
                                       TensorProto.FLOAT, [1, 10])],
        initializer=inits)
    onnx.save_model(helper.make_model(graph), str(path))
    return path


def test_graph_keep_list_prices_the_keep_list_on_the_graph():
    """Section 8.5's signal, recovered on the graph instead of the model.

    FP8 moved from the torch model to the ONNX file, and `nodes_to_exclude` is a
    list of node-name regexes that says nothing about how much weight it holds
    back. Without a share there is no plan-size ratio to compare the build
    against, so the share is recomputed from the graph - and this checks the
    arithmetic exactly, including the two parts that are easy to get wrong.
    """
    weights = {
        "m.x_embedder.weight": [10, 10],                            # kept, 100
        "m.proj_out.weight": [10, 10],                              # kept, 100
        "m.transformer_blocks.0.norm1.linear.weight": [20, 10],     # kept, 200
        "m.transformer_blocks.0.attn1.to_q.weight": [30, 10],       # hot,  300
        # The documented hazard: `proj_out` as a *substring* would also claim
        # every block's own proj_out, which is ordinary hot-path compute. exact
        # must mean exact here as it does on the torch side.
        "m.transformer_blocks.0.proj_out.weight": [40, 10],         # hot,  400
        # 1-D, so not a quantisable weight at all and not in either total.
        "m.transformer_blocks.0.norm1.linear.bias": [10],
    }
    keep = {"exact": ("x_embedder", "proj_out"), "contains": ("norm1.linear",)}
    with tempfile.TemporaryDirectory() as tmp:
        path = _tiny_onnx(Path(tmp) / "t.onnx", weights)
        report = graph_keep_list(path, keep)

    assert report["weight_initializers"] == 5, report["weight_initializers"]
    assert report["kept_weight_params"] == 400, report
    assert report["quantised_weight_params"] == 700, report
    assert report["total_weight_params"] == 1100, report
    assert abs(report["kept_weight_share"] - 400 / 1100) < 1e-12
    assert abs(report["predicted_plan_ratio_floor"]
               - (1 - (700 / 1100) / 2)) < 1e-12
    assert report["unmatched_patterns"] == [], report["unmatched_patterns"]
    # Escaped and anchored, because `.` in a regex matches any character and
    # ModelOpt treats these as regexes: an unescaped block name would claim
    # nodes nobody chose.
    assert report["nodes_to_exclude"] == [
        "^/m/proj_out/weight/MatMul$",
        "^/m/transformer_blocks/0/norm1/linear/weight/MatMul$",
        "^/m/x_embedder/weight/MatMul$"], report["nodes_to_exclude"]
    assert report["kept_modules"]["transformer_blocks.N.norm1.linear"] == 200
    print(f"[ok] graph keep-list holds {report['kept_weight_share']:.1%} of "
          f"weight, floor {report['predicted_plan_ratio_floor']:.3f}")


def test_graph_keep_list_refuses_what_it_cannot_exclude():
    """A node it cannot name, and a pattern that matches nothing.

    Both are silent failures by default. An unnamed node consuming a kept weight
    gets quantised with nothing reporting it - the same shape as a missing
    zero-point rewrite building an INT8 engine that looks fine - and a stale
    pattern is how FLUX.1's keep-list looked like a success against FLUX.2 while
    matching four of seven.
    """
    weights = {"m.x_embedder.weight": [10, 10],
               "m.transformer_blocks.0.attn1.to_q.weight": [30, 10]}
    keep = {"exact": ("x_embedder",), "contains": ()}
    with tempfile.TemporaryDirectory() as tmp:
        unnamed = _tiny_onnx(Path(tmp) / "u.onnx", weights, unnamed=True)
        try:
            graph_keep_list(unnamed, keep)
            raise AssertionError("an unnamed kept node must raise")
        except ValueError as exc:
            assert "no" in str(exc) and "name" in str(exc), exc

        named = _tiny_onnx(Path(tmp) / "n.onnx", weights)
        stale = graph_keep_list(named, {"exact": ("x_embedder",),
                                        "contains": ("time_text_embed",)})
        assert stale["unmatched_patterns"] == ["time_text_embed"], stale
        try:
            graph_keep_list(named, keep, min_expected=5)
            raise AssertionError("too few matches must raise")
        except ValueError as exc:
            assert "expected at least 5" in str(exc), exc
    print("[ok] an unnamed node raises and a stale pattern is reported")


def _fp8_onnx(path, violate: bool):
    """A quantised graph with one of each case the FP8 gate has to tell apart."""
    import onnx
    from onnx import TensorProto, helper

    inits = [
        helper.make_tensor("scale", TensorProto.FLOAT, [], [1.0]),
        # E4M3, which is the whole distinction between an FP8 engine and an
        # INT8 one that nothing reports. Raw bytes because numpy has no float8.
        helper.make_tensor("zp", TensorProto.FLOAT8E4M3FN, [], b"\x00",
                           raw=True),
        helper.make_tensor("m.x_embedder.weight", TensorProto.FLOAT16,
                           [4, 4], [0] * 16),
        helper.make_tensor("m.proj_out.weight", TensorProto.FLOAT16,
                           [4, 4], [0] * 16),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["xq"],
                         name="/q0"),
        helper.make_node("DequantizeLinear", ["xq", "scale", "zp"], ["xdq"],
                         name="/dq0"),
        # Two activation-by-activation MatMuls: attention. One fed by Q/DQ and
        # one not, so the coverage ratio has something to be wrong about.
        helper.make_node("MatMul", ["xdq", "xdq"], ["a0"], name="/attn/qk"),
        helper.make_node("MatMul", ["x", "x"], ["a1"], name="/attn/pv"),
        # Two kept nodes. The second is quantised when `violate`, which is the
        # silent failure the gate exists to catch: a regex that did not match.
        helper.make_node("MatMul", ["x", "m.x_embedder.weight"], ["p0"],
                         name="/m/x_embedder/MatMul"),
        helper.make_node("MatMul", ["xdq" if violate else "x",
                                    "m.proj_out.weight"], ["p1"],
                         name="/m/proj_out/MatMul"),
    ]
    graph = helper.make_graph(
        nodes, "fp8",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4, 4])],
        [helper.make_tensor_value_info("p1", TensorProto.FLOAT16, [1, 4, 4])],
        initializer=inits)
    onnx.save_model(helper.make_model(graph), str(path))
    return path


def test_fp8_graph_inspection_is_the_acceptance_gate():
    """FP8 or INT8, keep-list honoured or not, and whether attention is in it.

    Each of the three is a silent failure. An INT8 zero-point builds a perfectly
    good INT8 engine with nothing reporting it. A keep-list regex that fails to
    match quantises modulation while the build log says it did not. And whether
    attention got Q/DQ decides most of what FP8 can be worth here at all, since
    Phase 2 priced attention at 90% of Hunyuan's FLOPs.
    """
    excluded = ["^/m/x_embedder/MatMul$", "^/m/proj_out/MatMul$"]
    with tempfile.TemporaryDirectory() as tmp:
        bad = inspect_fp8_graph(_fp8_onnx(Path(tmp) / "bad.onnx", violate=True),
                                expected_inputs=("x",), excluded=excluded)
        good = inspect_fp8_graph(_fp8_onnx(Path(tmp) / "ok.onnx", violate=False),
                                 expected_inputs=("x",), excluded=excluded)

    assert bad["is_fp8"] and good["is_fp8"], bad["zero_point_dtypes"]
    assert bad["zero_point_dtypes"] == {"FLOAT8E4M3FN": 2}, bad
    assert bad["inputs_preserved"] and good["inputs_preserved"]
    # Attention is read the same way either side of the keep-list question.
    for report in (bad, good):
        assert report["attention_matmul"] == 2, report
        assert report["attention_matmul_quantised"] == 1, report
        assert report["attention_quantised_share"] == 0.5, report
    assert bad["kept_nodes_found"] == 2 and good["kept_nodes_found"] == 2
    assert bad["keep_list_violations"] == ["/m/proj_out/MatMul"], bad
    assert not bad["keep_list_honoured"]
    assert good["keep_list_violations"] == [] and good["keep_list_honoured"]
    print("[ok] the FP8 gate catches an unhonoured keep-list and prices "
          "attention at 50% coverage")


def test_calibration_arrays_pick_the_widest_trajectory_not_the_first():
    """Captured forwards into graph inputs, and which ones get used.

    Two things the ONNX route forced and both are easy to get wrong:

      * The text axis is dynamic, so a capture over several prompts produces
        rows of different widths and a single ndarray cannot hold them. The
        groups are therefore different *prompts*, and choosing between them is a
        calibration decision, not bookkeeping: FP8's per-tensor amax is set by
        the range a tensor takes along the trajectory, and one prompt's forwards
        already span the whole sigma range including the unconditional pass. So
        on a tie the wider timestep span wins.
      * image_embeds is never captured, because it is structurally zero on the
        T2V path - that is what selects the task - so it has to be synthesised
        from the spec or the graph gets fed nothing for one of its inputs.
    """
    import torch

    spec = type(HUNYUAN_15_720P)(**{**HUNYUAN_15_720P.__dict__,
                                    "image_tokens": 8, "image_dim": 16})

    def row(text_len, timestep):
        return {"hidden_states": torch.zeros(1, 65, 2, 3, 4,
                                             dtype=torch.bfloat16),
                "timestep": torch.tensor([float(timestep)],
                                         dtype=torch.bfloat16),
                "encoder_hidden_states": torch.zeros(1, text_len, 3584,
                                                     dtype=torch.bfloat16),
                "encoder_hidden_states_2": torch.zeros(1, 256, 1472,
                                                       dtype=torch.bfloat16)}

    # Same size, so only the span can decide. The narrow group is first, which
    # is what a "take the first group" implementation would have chosen.
    narrow = [row(30, 500) for _ in range(4)]
    wide = [row(20, t) for t in (900, 700, 300, 100)]
    arrays, meta = onnx_calibration_arrays(narrow + wide, spec,
                                           dtype="float16", limit=8)

    assert meta["shape_groups"] == 2 and meta["group_sizes"] == [4, 4], meta
    assert meta["samples_used"] == 4 and meta["discarded_other_shapes"] == 4
    assert meta["timestep_span"] == 800.0, meta["timestep_span"]
    assert meta["chosen_shapes"]["encoder_hidden_states"] == [1, 20, 3584], meta
    # Every graph input present, in the graph's dtype. bfloat16 in, float16 out,
    # because numpy cannot hold bfloat16 at all - which is the whole reason this
    # function exists rather than a one-line comprehension at the call site.
    assert sorted(arrays) == sorted(spec.transformer_inputs), sorted(arrays)
    for name, array in arrays.items():
        assert str(array.dtype) == "float16", (name, array.dtype)
        assert array.shape[0] == 4, (name, array.shape)
    assert arrays["image_embeds"].shape == (4, 8, 16), arrays["image_embeds"].shape
    assert not arrays["image_embeds"].any(), "image_embeds selects T2V by being zero"
    print(f"[ok] calibration took the group spanning {meta['timestep_span']:.0f} "
          f"timesteps over the one spanning 0")


def test_graph_keep_list_counts_only_what_a_gemm_consumes():
    """Weight-shaped is not the same as weight, and Wan is the reason.

    Wan carries its per-block modulation as a 3-D `scale_shift_table` parameter
    that feeds an Add, and a rope frequency table is a 2-D buffer that feeds
    nothing like a GEMM. Both are initializers with two dimensions or more, and
    neither is anything FP8 shrinks. Counting them would inflate the
    denominator and so understate the keep-list's share - which matters because
    both FP8 builds refuse to run when the graph share and the meta-model share
    disagree, and the meta-model counts Linear and Conv weights only.

    The other half has to hold at the same time: a weight reached through a
    Transpose still counts. An unoptimised export puts one between every Linear
    weight and its MatMul, and a detector that missed those found 4 weights in a
    graph that has dozens and then reported a share over the four.
    """
    import onnx
    from onnx import TensorProto, helper

    def tensor(name, dims):
        count = 1
        for d in dims:
            count *= d
        return helper.make_tensor(name, TensorProto.FLOAT, dims, [0.0] * count)

    inits = [tensor("m.proj_out.weight", [10, 10]),              # 100, a weight
             # [out, in] behind a Transpose, which is what an *unoptimised*
             # export looks like: still that MatMul's weight.
             tensor("m.ffn.weight", [40, 10]),                   # 400, a weight
             tensor("m.blocks.0.scale_shift_table", [1, 6, 10]), # 60,  an Add
             tensor("m.rope.freqs", [20, 4])]                    # 80,  unused
    nodes = [helper.make_node("MatMul", ["x", "m.proj_out.weight"], ["p"],
                              name="/m/proj_out/MatMul"),
             helper.make_node("Transpose", ["m.ffn.weight"], ["wt"],
                              name="/m/ffn/Transpose"),
             helper.make_node("MatMul", ["p", "wt"], ["f"],
                              name="/m/ffn/MatMul"),
             helper.make_node("Add", ["f", "m.blocks.0.scale_shift_table"],
                              ["out"], name="/m/blocks/0/Add")]
    graph = helper.make_graph(
        nodes, "wanish",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 10])],
        initializer=inits)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w.onnx"
        onnx.save_model(helper.make_model(graph), str(path))
        report = graph_keep_list(path, {"exact": ("proj_out",), "contains": ()})

    assert report["weight_initializers"] == 2, report["weight_initializers"]
    assert report["total_weight_params"] == 500, report
    assert report["kept_weight_params"] == 100, report
    assert report["quantised_weight_params"] == 400, report
    print("[ok] a weight behind a Transpose counts; a modulation table and a "
          "rope buffer do not")


def test_plan_size_gate_reproduces_both_measured_flux_plans():
    """Section 8.5's gate, calibrated on the only two outcomes ever measured.

    | | floor | measured ratio | above floor | FP8 was |
    |---|---|---|---|---|
    | FLUX.1 | 0.666 | 0.82 | +0.15 | slower |
    | FLUX.2 | 0.503 | 0.51 | +0.01 | 1.35x faster |

    Those two distances are the scale. A gate whose thresholds did not separate
    them would be a gate that could not have told the two cases apart at the
    time, which is the only test of it available before Phase 4's own plans
    exist.
    """
    flux1 = plan_size_ratio(82, 100, 0.668)
    flux2 = plan_size_ratio(51, 100, 0.994)
    assert abs(flux1["predicted_floor"] - 0.666) < 1e-3, flux1
    assert abs(flux2["predicted_floor"] - 0.503) < 1e-3, flux2
    # The one that was slower reads as the one that was slower.
    assert "slower" in flux1["verdict"], flux1["verdict"]
    assert "1.35x" in flux2["verdict"], flux2["verdict"]
    assert flux1["above_floor"] > flux2["above_floor"]

    # Beyond both, the method is in question rather than the model, and that is
    # the brief's own number: 0.75 against a floor of 0.508.
    wan_falsified = plan_size_ratio(76, 100, 0.984)
    assert "falsifies" in wan_falsified["verdict"], wan_falsified
    # And a plan that did not shrink at all is its own finding, not a band.
    assert "not a quantised build" in plan_size_ratio(100, 100, 0.5)["verdict"]
    print(f"[ok] plan-size gate: FLUX.1 +{flux1['above_floor']:.3f} reads "
          f"slower, FLUX.2 +{flux2['above_floor']:.3f} reads paid")


def test_spec_gate_rejects_a_keep_list_that_names_a_container():
    """The check that passed a keep-list protecting nothing, for three phases.

    `x_embedder` is an nn.Module holding a Conv3d called `proj`. It owns no
    weight, nothing iterates it, no initializer carries its name, and FP8
    quantises the layer underneath while every count says the pattern matched.
    The old check compared patterns against `model.named_modules()`, which
    includes containers, so it agreed. It has to compare against the modules
    that actually have weights, and say which child was meant.
    """
    import torch

    class Container(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv3d(4, 8, 1)

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x_embedder = Container()
            self.proj_out = torch.nn.Linear(8, 4)
            self.time_proj = torch.nn.Module()      # no weight anywhere

        def forward(self, hidden_states, timestep, encoder_hidden_states):
            return hidden_states

    spec = type(WAN22_A14B)(**{
        **WAN22_A14B.__dict__, "name": "toy", "experts": (),
        "keep_lists": {"as_written": {"exact": ("x_embedder", "proj_out"),
                                      "contains": ("time_proj",)},
                       "fixed": {"exact": ("x_embedder.proj", "proj_out"),
                                 "contains": ()}}})
    report = check_spec_against_model(spec, Toy())
    bad = report["unmatched_keep_patterns"]

    assert "fixed" not in bad, bad
    assert bad["as_written"]["exact"] == ["x_embedder"], bad
    assert bad["as_written"]["contains"] == ["time_proj"], bad
    # And it says what to write instead, because "matched nothing" and "named a
    # container" have different fixes and only one of them is a typo.
    assert bad["as_written"]["candidates"]["x_embedder"] == ["x_embedder.proj"]
    assert "x_embedder" in bad["as_written"]["named_a_container"], bad
    # time_proj owns no weight at any depth, so there is no child to suggest.
    assert bad["as_written"]["candidates"].get("time_proj") == [], bad
    print("[ok] a keep-list naming a container is rejected, with the child named")


def test_attention_matmuls_survive_the_transpose_an_unoptimised_export_adds():
    """Attention is a MatMul with no weight behind either input, at any depth.

    The naive version - "no initializer among its inputs" - is right on an
    optimised graph and wrong on the graphs this project now exports. With the
    exporter's optimiser off, a Linear's [out, in] weight reaches its MatMul
    through a Transpose, so neither input is an initializer and every projection
    counts as attention: 774 of them on the Hunyuan graph instead of 112.

    That number is not cosmetic. It is the denominator of the measurement that
    decides most of section 8, since Phase 2 priced attention at 90% of
    Hunyuan's FLOPs and ModelOpt only quantises attention MatMuls when the graph
    matches its fp8 fMHA v2 pattern.
    """
    import onnx
    from onnx import TensorProto, helper

    inits = [helper.make_tensor("m.a.weight", TensorProto.FLOAT, [4, 4],
                                [0.0] * 16),
             helper.make_tensor("m.b.weight", TensorProto.FLOAT, [4, 4],
                                [0.0] * 16)]
    nodes = [
        # A projection, weight straight in: the optimised shape.
        helper.make_node("MatMul", ["x", "m.a.weight"], ["p"], name="/proj/a"),
        # A projection behind a Transpose: the unoptimised shape.
        helper.make_node("Transpose", ["m.b.weight"], ["wt"], name="/t"),
        helper.make_node("MatMul", ["p", "wt"], ["q"], name="/proj/b"),
        # And a Cast on top of that, because an export puts those in too.
        helper.make_node("Cast", ["m.b.weight"], ["wc"], name="/c",
                         to=TensorProto.FLOAT),
        helper.make_node("MatMul", ["q", "wc"], ["r"], name="/proj/c"),
        # Attention: both sides are activations.
        helper.make_node("MatMul", ["p", "q"], ["s"], name="/attn/qk"),
        helper.make_node("MatMul", ["s", "r"], ["out"], name="/attn/pv"),
    ]
    graph = helper.make_graph(
        nodes, "attn",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=inits)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.onnx"
        onnx.save_model(helper.make_model(graph), str(path))
        loaded = onnx.load(str(path), load_external_data=False).graph

    found = attention_matmuls(loaded)
    assert sorted(found) == ["/attn/pv", "/attn/qk"], found
    print(f"[ok] {len(found)} attention MatMuls found past a Transpose and a "
          f"Cast, with 3 projections rejected")


def test_fold_split_to_sequence_takes_arity_from_the_split_not_the_readers():
    """The bug TensorRT caught, and the rule that fixes it.

    The fold derived how many pieces a split has from how many SequenceAt nodes
    read it. That is wrong whenever the graph consumes only some of them: a
    `chunk(6)` over a 12288 axis with two readers became `Split(num_outputs=2)`,
    cutting 6144-wide pieces instead of 2048-wide ones. Nothing upstream
    complained; it surfaced as

        node_mul_9061 (Mul): INVALID_NODE
        broadcast dimensions must be conformable

    at TensorRT parse time, hundreds of nodes later.

    So the arity comes from the split specification. Explicit sizes give it
    outright; a scalar chunk gives it with a static axis to divide; and with
    neither, the fold declines rather than inventing one. Unread pieces get an
    empty output name, which is how ONNX spells "not produced".
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    def tensor(value, name):
        return numpy_helper.from_array(np.array(value, dtype=np.int64), name)

    inits = [tensor([2, 2], "sizes"), tensor(2, "chunk2"),
             tensor(0, "i0"), tensor(1, "i1"), tensor(4, "i4"),
             numpy_helper.from_array(
                 np.zeros((1, 12), dtype=np.float32), "weight")]
    nodes = [
        # Explicit sizes, both pieces read: folds to a 2-output Split.
        helper.make_node("SplitToSequence", ["x", "sizes"], ["s1"],
                         name="/both", axis=1),
        helper.make_node("SequenceAt", ["s1", "i0"], ["a"], name="/at_a"),
        helper.make_node("SequenceAt", ["s1", "i1"], ["b"], name="/at_b"),
        # Explicit sizes, only the second piece read. Still arity 2 - the first
        # output is simply not produced. Under the old rule this became a
        # 1-output split, silently changing every piece's width.
        helper.make_node("SplitToSequence", ["x", "sizes"], ["s2"],
                         name="/partial", axis=1),
        helper.make_node("SequenceAt", ["s2", "i1"], ["c"], name="/at_c"),
        # A scalar chunk over a *static* axis: arity is extent / chunk = 6,
        # and only one piece is read. This is the shape of the real bug.
        helper.make_node("SplitToSequence", ["weight", "chunk2"], ["s3"],
                         name="/scalar", axis=1),
        helper.make_node("SequenceAt", ["s3", "i4"], ["d"], name="/at_d"),
        # And one that must be declined: no split input at all, so nothing in
        # the graph says how many pieces there are.
        helper.make_node("SplitToSequence", ["x"], ["s4"], name="/nospec",
                         axis=1),
        helper.make_node("SequenceAt", ["s4", "i0"], ["e"], name="/at_e"),
    ]
    graph = helper.make_graph(
        nodes, "folds",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2])],
        initializer=inits)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.onnx"
        onnx.save_model(helper.make_model(graph), str(path))
        report = fold_split_to_sequence(path)
        after = onnx.load(str(path), load_external_data=False).graph

    assert report["folded"] == 3, report
    assert len(report["skipped"]) == 1, report["skipped"]
    assert "arity is unknowable" in report["skipped"][0]["why"], report["skipped"]

    splits = {n.name: list(n.output) for n in after.node
              if n.op_type == "Split"}
    assert splits["/both_folded"] == ["a", "b"], splits
    # The partially read one keeps arity 2, with the unread piece unnamed.
    assert splits["/partial_folded"] == ["", "c"], splits
    # And the scalar case computes 12 / 2 = 6 pieces from the static extent,
    # placing the single reader at index 4 - not at index 0 of a 1-way split.
    assert splits["/scalar_folded"] == ["", "", "", "", "d", ""], splits
    print("[ok] arity comes from the split: 2, 2 with a gap, and 6 from a "
          "static extent; an unspecified split is declined")


def test_inline_constant_nodes_is_an_identity_tensorrt_needs():
    """The second canonicalisation `optimize=False` costs us.

    TensorRT requires several op inputs to be initializers rather than computed
    tensors, and refuses the graph otherwise:

        ReduceMean (reduceTensor): UNSUPPORTED_NODE: Assertion failed:
        inputAxes.is_weights(): Axis input must be an initializer!

    An unoptimised torch export feeds all of those from Constant nodes. Moving a
    Constant's value into the initializer list cannot change a number - an
    initializer *is* a fixed tensor under a name - which is what makes this
    safe to do in place on a 28.7 GB graph.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    axes = numpy_helper.from_array(np.array([-1], dtype=np.int64))
    nodes = [
        helper.make_node("Constant", [], ["axes"], name="/c", value=axes),
        helper.make_node("ReduceMean", ["x", "axes"], ["m"], name="/mean"),
        # The scalar spelling, which torch does not emit but the spec allows.
        helper.make_node("Constant", [], ["two"], name="/c2", value_int=2),
        # And one that must be left alone: its output is a graph output, so it
        # has to stay produced by a node.
        helper.make_node("Constant", [], ["out"], name="/c3", value=axes),
    ]
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("m", TensorProto.FLOAT, [1, 1]),
         helper.make_tensor_value_info("out", TensorProto.INT64, [1])])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.onnx"
        onnx.save_model(helper.make_model(graph), str(path))
        report = inline_constant_nodes(path)
        after = onnx.load(str(path), load_external_data=False).graph

    assert report["inlined"] == 2, report
    assert len(report["skipped"]) == 1, report["skipped"]
    assert "graph output" in report["skipped"][0]["why"], report["skipped"]
    assert [n.op_type for n in after.node] == ["ReduceMean", "Constant"], \
        [n.op_type for n in after.node]
    values = {i.name: numpy_helper.to_array(i) for i in after.initializer}
    # The values survive exactly, dtype included - rebuilding a TensorProto
    # field by field is how an int64 axis quietly becomes an int32 one.
    assert values["axes"].tolist() == [-1], values["axes"]
    assert values["axes"].dtype == np.int64, values["axes"].dtype
    assert values["two"].tolist() == 2, values["two"]
    print("[ok] constants inlined with dtypes intact, graph output left alone")


def test_canonicalise_keeps_every_parameter_name():
    """The invariant the whole `optimize=False` approach rests on.

    Canonicalising exists so a graph exported without the dynamo optimiser can
    still be parsed by TensorRT. It is only worth doing if it does not
    reintroduce the thing the optimiser was turned off to avoid - weights
    losing their parameter names, which costs the keep-list `proj_out`.

    So canonicalise_for_tensorrt measures the named weight share before and
    after and reports a drop as a finding. This checks that it reports
    truthfully on a graph where the answer is known, and that it works with
    onnxscript absent: `fold_constants` is reported unavailable and the two
    local steps still run, which is the behaviour a machine without the export
    image needs.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    sizes = numpy_helper.from_array(np.array([2, 2], dtype=np.int64), "sizes")
    weight = numpy_helper.from_array(
        np.zeros((4, 4), dtype=np.float32), "m.proj_out.weight")
    axes = numpy_helper.from_array(np.array([-1], dtype=np.int64))
    nodes = [
        helper.make_node("MatMul", ["x", "m.proj_out.weight"], ["p"],
                         name="/m/proj_out/MatMul"),
        helper.make_node("SplitToSequence", ["p", "sizes"], ["seq"],
                         name="/split", axis=1),
        helper.make_node("SequenceAt", ["seq", "i0"], ["a"], name="/at0"),
        helper.make_node("SequenceAt", ["seq", "i1"], ["b"], name="/at1"),
        helper.make_node("Constant", [], ["ax"], name="/c", value=axes),
        helper.make_node("ReduceMean", ["a", "ax"], ["m"], name="/mean"),
        # reduction="none" is ScatterND's own default, so removing it changes
        # nothing - and TensorRT asserts on the attribute's presence.
        helper.make_node("ScatterND", ["p", "idx", "upd"], ["s"],
                         name="/scatter", reduction="none"),
        # And one that means something, which must survive and be reported.
        helper.make_node("ScatterND", ["s", "idx", "upd"], ["s2"],
                         name="/scatter_add", reduction="add"),
        helper.make_node("Add", ["m", "b"], ["out"], name="/add"),
    ]
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2])],
        initializer=[sizes, weight,
                     numpy_helper.from_array(
                         np.zeros((1, 1), dtype=np.int64), "idx"),
                     numpy_helper.from_array(
                         np.zeros((1, 4), dtype=np.float32), "upd"),
                     numpy_helper.from_array(np.array(0, dtype=np.int64), "i0"),
                     numpy_helper.from_array(np.array(1, dtype=np.int64), "i1")])

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.onnx"
        onnx.save_model(helper.make_model(graph), str(path))
        report = canonicalise_for_tensorrt(path)
        after = onnx.load(str(path), load_external_data=False).graph

    assert report["sequences_folded"] == 1, report
    assert report["constants_inlined"] == 1, report
    # The no-op attribute is removed; the one carrying real behaviour is not,
    # and is reported so the next refusal of this shape is a finding rather
    # than a silent change to what the graph computes.
    assert report["noop_attributes_stripped"] == 1, report
    assert report["attributes_kept_meaningful"] == [
        {"node": "/scatter_add", "attribute": "reduction", "value": "add"}], \
        report["attributes_kept_meaningful"]
    assert report["sequence_ops_left"] == {}, report
    assert report["constants_left"] == 0, report
    # The guarantee, stated as a number rather than as a claim.
    scatters = [n for n in after.node if n.op_type == "ScatterND"]
    attrs = {n.name: [a.name for a in n.attribute] for n in scatters}
    assert attrs == {"/scatter": [], "/scatter_add": ["reduction"]}, attrs
    assert report["named_weight_share_before"] == 1.0, report
    assert report["named_weight_share_after"] == 1.0, report
    assert report["named_weight_share_lost"] == 0.0, report
    assert report["names_preserved"] is True, report
    # And the weight is still findable by the name a keep-list would use.
    assert "m.proj_out.weight" in {i.name for i in after.initializer}
    # onnxscript is only in the export image, so the local run must say so
    # rather than fail - the other two steps are the ones under test here.
    assert isinstance(report["constant_folding"], dict), report
    print(f"[ok] canonicalising kept 100% of names; folding "
          f"{'ran' if report['constant_folding'].get('available') else 'absent locally'}")


def test_recover_weight_names_matches_by_content_and_reports_ambiguity():
    """Recovering names on a buildable graph, and refusing to guess.

    `optimize=False` keeps every parameter name and produces a graph TensorRT
    will not build at the envelope. `optimize=True` produces one it will, with
    the main data path renamed to `val_9711`. The weights are the same bytes in
    both, so content recovers the correspondence - and shape does not, which is
    measured: a shape-anchored keep-list would hold 444 of Hunyuan's hot
    modules out of FP8 and report seven.

    The part that matters as much as the matching is the refusal. Two weights
    with identical content cannot be told apart, and a keep-list acting on a
    guess would quantise a layer it claimed to protect. Those are listed as
    ambiguous instead.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    rng = np.random.default_rng(0)
    unique_a = rng.standard_normal((4, 4), dtype=np.float32)
    unique_b = rng.standard_normal((4, 4), dtype=np.float32)
    shared = np.zeros((4, 4), dtype=np.float32)   # two of these, byte-identical

    def build(path, names):
        inits = [numpy_helper.from_array(value, name)
                 for name, value in names.items()]
        graph = onnx.helper.make_graph(
            [], "g", [], [], initializer=inits)
        onnx.save_model(onnx.helper.make_model(graph), str(path))

    with tempfile.TemporaryDirectory() as tmp:
        named = Path(tmp) / "named.onnx"
        renamed = Path(tmp) / "renamed.onnx"
        build(named, {"m.proj_out.weight": unique_a,
                      "m.blocks.0.ffn.weight": unique_b,
                      "m.a.bias2d": shared, "m.b.bias2d": shared})
        # The same weights, as the optimiser would leave them.
        build(renamed, {"val_11": unique_a, "val_22": unique_b,
                        "val_33": shared, "val_44": shared})
        report = recover_weight_names(named, renamed)

    assert report["matched"] == 2, report["mapping"]
    assert report["mapping"]["val_11"] == "m.proj_out.weight", report["mapping"]
    assert report["mapping"]["val_22"] == "m.blocks.0.ffn.weight", report["mapping"]
    # The byte-identical pair is refused, not guessed at.
    assert report["ambiguous_count"] == 1, report["ambiguous"]
    assert sorted(report["ambiguous"][0]["named"]) == ["m.a.bias2d", "m.b.bias2d"]
    assert report["renamed_without_a_match_count"] == 0, report
    print(f"[ok] {report['matched']} names recovered by content, "
          f"{report['ambiguous_count']} ambiguous group refused")


def test_insert_fp8_qdq_wraps_both_operands_and_obeys_the_keep_list():
    """FP8 written by us, because ModelOpt cannot run this graph.

    Three attempts closed the ONNX route, the decisive one being that
    onnxruntime partitions the graph and the partition cuts the attention
    pattern, so TensorRT cannot fuse what it is handed. The scales therefore
    come from PyTorch - where attention fuses - and the nodes are written here.

    What has to be true, and each is checked:

      * **Both operands.** Quantising only the weight leaves the GEMM running
        in fp16 against a dequantised weight and buys nothing; the tensor-core
        path needs both sides in FP8.
      * **Scale is amax/448**, 448 being E4M3's largest finite magnitude, so a
        tensor's extreme lands on the format's extreme and nothing clips.
      * **E4M3 zero-points.** The distinction between an FP8 engine and an INT8
        one that nothing reports.
      * **The keep-list holds.** The same patterns, applied to the same torch
        module names, so one decision keeps one meaning across model, graph and
        engine.
      * **Attention is untouched here**, having no weight to quantise against -
        it is TensorRT's own fMHA path that would carry it.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # fp16 weights, as the real graph has, so the scale dtype is under test
    # too: DequantizeLinear's output type follows its scale's, and an fp32
    # scale in an fp16 graph fails at TensorRT parse with "SUM must have same
    # input types. But they are of types Float and Half."
    inits = [
        numpy_helper.from_array(np.ones((4, 4), np.float16),
                                "m.blocks.0.attn1.to_q.weight"),
        numpy_helper.from_array(np.ones((4, 4), np.float16),
                                "m.proj_out.weight"),
    ]
    nodes = [
        # A weight that reaches its MatMul through a Transpose, which is what
        # every Linear looks like in an `optimize=False` export. Looking only
        # at direct inputs found 4 weighted GEMMs in a 407-weight graph and
        # quantised none of them.
        helper.make_node("Transpose", ["m.blocks.0.attn1.to_q.weight"],
                         ["wt"], name="/t", perm=[1, 0]),
        helper.make_node("MatMul", ["x", "wt"], ["q"], name="/to_q"),
        # And one whose weight feeds in unaltered, as a Conv's does.
        helper.make_node("MatMul", ["q", "m.proj_out.weight"], ["p"],
                         name="/proj_out"),
        # No weight behind either side: attention, and not this pass's
        # business - TensorRT's own fMHA path carries it.
        helper.make_node("MatMul", ["q", "q"], ["attn"], name="/attn"),
        helper.make_node("Add", ["p", "attn"], ["out"], name="/add"),
    ]
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 4])],
        initializer=inits)
    amax = {"amax": {
        "blocks.0.attn1.to_q": {"weight": 4.0, "input": 8.0},
        "proj_out": {"weight": 1.0, "input": 2.0},
        # Captured but never reached by a forward: no range, so no scale.
        "blocks.0.dead": {"weight": 1.0, "input": 0.0},
    }}
    keep = {"exact": ("proj_out",), "contains": ()}

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "q.onnx"
        onnx.save_model(helper.make_model(graph), str(path))
        report = insert_fp8_qdq(path, amax, keep)
        after = onnx.load(str(path), load_external_data=False).graph

    assert report["quantised_gemms"] == 1, report
    assert report["kept_by_keeplist"] == 1, report
    ops = {}
    for node in after.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    # Two pairs: one for the activation, one for the weight.
    assert ops["QuantizeLinear"] == 2 and ops["DequantizeLinear"] == 2, ops
    assert ops["MatMul"] == 3, ops
    # The Transpose survives: Q/DQ wraps the tensor entering the GEMM, and
    # TensorRT folds the pair back through it into the weight at build time.
    assert ops["Transpose"] == 1, ops

    assert report["scale_dtype"] == "FLOAT16", report["scale_dtype"]
    scale_types = {onnx.TensorProto.DataType.Name(i.data_type)
                   for i in after.initializer if i.name.endswith("_scale")}
    assert scale_types == {"FLOAT16"}, scale_types
    scales = {i.name: float(numpy_helper.to_array(i))
              for i in after.initializer if i.name.endswith("_scale")}
    assert len(scales) == 2, scales
    # fp16 cannot hold 4/448 exactly, so the tolerance is the format's.
    assert abs(min(scales.values()) - 4.0 / 448) < 1e-5, scales
    assert abs(max(scales.values()) - 8.0 / 448) < 1e-5, scales

    zero_points = {onnx.TensorProto.DataType.Name(i.data_type)
                   for i in after.initializer if i.name.endswith("_zero")}
    assert zero_points == {"FLOAT8E4M3FN"}, zero_points

    # The quantised GEMM reads dequantised tensors; the kept one is unchanged;
    # attention never had a weight to wrap.
    by_name = {n.name: list(n.input) for n in after.node}
    assert all(i.endswith("_dq") for i in by_name["/to_q"]), by_name["/to_q"]
    # The weight-side Q/DQ reads the Transpose's output, not the initializer.
    weight_q = next(n for n in after.node
                    if n.op_type == "QuantizeLinear" and n.input[0] == "wt")
    assert weight_q.name.endswith("_w_QuantizeLinear"), weight_q.name
    assert by_name["/proj_out"] == ["q", "m.proj_out.weight"], by_name
    assert by_name["/attn"] == ["q", "q"], by_name
    print(f"[ok] {report['quantised_gemms']} GEMM quantised on both operands "
          f"at amax/448, keep-list held {report['kept_by_keeplist']}")


def test_demote_fp32_retypes_declarations_and_leaves_stash_type_alone():
    """The experiment the benchmark pointed at, and its deliberate exclusions.

    An FP8 build must be strongly typed, so it gets exactly the precisions the
    graph declares - and these graphs declare fp32 wherever the model writes
    `.float()`. The FP8 plan came out 46% fp32 against the fp16 plan's 4.6%,
    measured 1.008x on Wan and 0.939x on Hunyuan.

    What this retypes and what it must not:

      * Cast-to-FLOAT becomes Cast-to-FLOAT16.
      * Inline FLOAT initializers are converted; external ones are reported,
        not converted, because the weights live in a multi-gigabyte sidecar and
        are already fp16 - a FLOAT one there is a finding.
      * `stash_type` is left alone. It selects an accumulation precision, fp16
        accumulation in a normaliser is what silently degrades output, and it
        is not an fp32 *tensor* in the plan regardless.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inits = [numpy_helper.from_array(
                 np.ones((2, 2), dtype=np.float32), "m.w"),
             numpy_helper.from_array(
                 np.array([1, 2], dtype=np.int64), "shape")]
    nodes = [
        helper.make_node("Cast", ["x"], ["xf"], name="/up",
                         to=TensorProto.FLOAT),
        helper.make_node("LayerNormalization", ["xf"], ["n"], name="/ln",
                         stash_type=1, axis=-1),
        helper.make_node("Cast", ["n"], ["back"], name="/down",
                         to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["back", "shape"], ["out"], name="/r"),
    ]
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [2, 2])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=inits)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "d.onnx"
        onnx.save_model(helper.make_model(graph), str(path))
        report = demote_fp32_in_graph(path)
        after = onnx.load(str(path), load_external_data=False).graph

    assert report["casts_retyped"] == 1, report
    assert report["inline_initializers_demoted"] == 1, report
    assert report["declarations_retyped"] == 1, report
    assert report["external_fp32_count"] == 0, report
    assert report["external_initializers_converted"] == 0, report

    casts = {n.name: next(a.i for a in n.attribute if a.name == "to")
             for n in after.node if n.op_type == "Cast"}
    assert casts["/up"] == TensorProto.FLOAT16, casts
    assert casts["/down"] == TensorProto.FLOAT16, casts
    types = {i.name: i.data_type for i in after.initializer}
    assert types["m.w"] == TensorProto.FLOAT16, types
    # The int64 shape tensor is untouched - demoting it would be nonsense.
    assert types["shape"] == TensorProto.INT64, types
    assert after.output[0].type.tensor_type.elem_type == TensorProto.FLOAT16
    # And the accumulation type survives.
    stash = next(a.i for n in after.node if n.op_type == "LayerNormalization"
                 for a in n.attribute if a.name == "stash_type")
    assert stash == 1, f"stash_type was changed to {stash}"
    print("[ok] fp32 declarations demoted; int64 and stash_type untouched")


def test_demote_fp32_converts_external_weights_rather_than_leaving_a_mix():
    """A partial demotion is worse than none, measured.

    The first version of this pass skipped external fp32 initializers - the
    weights live in a multi-gigabyte sidecar - and reported them. On Wan that
    left 127 fp32 weights against freshly demoted fp16 activations, and
    TensorRT refused the build outright:

        node_linear: IMatrixMultiplyLayer must have same input types.
        `A` is of type Half and `B` is of type Float.

    Before demotion both operands were fp32 and it built. So the pass has to
    convert them, which is safe because an fp32 weight in an fp16 export is one
    of diffusers' `_keep_in_fp32_modules` and small - 0.03B of Wan's 14.29B.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        weight = np.arange(6, dtype=np.float32).reshape(2, 3) + 0.5
        (root / "w.bin").write_bytes(weight.tobytes())

        external = onnx.TensorProto()
        external.name = "m.norm1.weight"
        external.data_type = TensorProto.FLOAT
        external.dims.extend([2, 3])
        external.data_location = onnx.TensorProto.EXTERNAL
        for key, value in (("location", "w.bin"), ("offset", "0"),
                           ("length", str(weight.nbytes))):
            entry = external.external_data.add()
            entry.key, entry.value = key, value

        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "m.norm1.weight"], ["out"],
                              name="/node_linear")],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 2])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 3])],
            initializer=[external])
        path = root / "e.onnx"
        onnx.save_model(helper.make_model(graph), str(path))

        report = demote_fp32_in_graph(path)
        after = onnx.load(str(path), load_external_data=False).graph

    assert report["external_initializers_converted"] == 1, report
    assert report["external_fp32_count"] == 0, report
    assert report["external_bytes_read"] == weight.nbytes, report
    init = after.initializer[0]
    assert init.data_type == TensorProto.FLOAT16, init.data_type
    assert init.data_location != onnx.TensorProto.EXTERNAL, "still external"
    # The values survive the conversion, to fp16's precision.
    got = numpy_helper.to_array(init)
    assert np.allclose(got.astype(np.float32), weight, atol=1e-3), got
    print("[ok] external fp32 weights converted in place, values intact")


# --------------------------------------------------------------------------- #
# EngineTransformer: a plan standing where the diffusers transformer stands
# --------------------------------------------------------------------------- #
#
# Every failure below renders a clip rather than raising, which is why they are
# tested here and not discovered on an H200.


class _FakeEngine:
    """TRTEngine's surface, without TensorRT.

    `infer` records what it was handed, so a test can assert the mapping is by
    name rather than by position, and returns one latent-shaped output.
    """

    def __init__(self, inputs, latent):
        self.inputs = list(inputs)
        self.outputs = ["noise_pred"]
        self.latent = latent
        self.seen = None

    def infer(self, feeds):
        import torch

        self.seen = feeds
        return {"noise_pred": torch.zeros(self.latent, dtype=torch.float16)}


def _hunyuan_shim(**kwargs):
    """A shim around Hunyuan's spec, which is the one with a neutralised mask."""
    spec = HUNYUAN_15_720P
    latent = [1, spec.latent_channels, 9, 12, 16]
    dims = {"latent": latent, "patch_size": list(spec.patch_size),
            "tokens": 1728, "precision": "fp8", "experts": ["single"]}
    engine = _FakeEngine(spec.transformer_inputs, latent)
    return EngineTransformer(engine, spec, dims, device="cpu", **kwargs), engine


def _hunyuan_feeds(spec, latent, text_len=None):
    import torch

    feeds = {
        "hidden_states": torch.zeros(latent, dtype=torch.float16),
        "timestep": torch.tensor([500.0], dtype=torch.float16),
        "encoder_hidden_states": torch.zeros(
            1, text_len or spec.text_len, spec.text_dim, dtype=torch.float16),
    }
    if "encoder_hidden_states_2" in spec.transformer_inputs:
        feeds["encoder_hidden_states_2"] = torch.zeros(
            1, spec.text_2_len, spec.text_2_dim, dtype=torch.float16)
    if "image_embeds" in spec.transformer_inputs:
        feeds["image_embeds"] = torch.zeros(
            1, spec.image_tokens, spec.image_dim, dtype=torch.float16)
    return feeds


def _refuses(call, *, contains, what):
    """Assert a placement error whose message contains each fragment."""
    try:
        call()
    except EnginePlacementError as exc:
        for fragment in contains:
            assert fragment.lower() in str(exc).lower(), \
                f"FAIL: {what}: message must mention {fragment!r}, got: {exc}"
        print(f"[vid]   OK {what}")
    else:
        raise AssertionError(f"FAIL: {what} must raise, not render")


def test_engine_transformer_maps_inputs_by_name():
    """Fed by name, and the prediction arrives as `.sample`."""
    shim, engine = _hunyuan_shim()
    feeds = _hunyuan_feeds(shim.spec, list(shim.latent))

    out = shim(**feeds)

    assert set(engine.seen) == set(engine.inputs)
    for name in engine.inputs:
        assert engine.seen[name] is feeds[name], \
            f"FAIL: {name} was not the tensor passed under that name"
    assert tuple(out.sample.shape) == shim.latent
    assert out[0] is out.sample
    print("[vid]   OK every engine input bound by name, output as .sample")


def test_engine_transformer_refuses_a_padded_mask():
    """The failure this class exists to prevent.

    A neutralised mask that is not all-ones means the engine - which cannot see
    it - attends to the masked positions and renders a plausible clip that is
    not the reference. Nothing downstream would notice.
    """
    import torch

    spec = HUNYUAN_15_720P
    assert spec.neutralised_inputs, "this test needs a neutralised argument"
    name = spec.neutralised_inputs[0]

    shim, _ = _hunyuan_shim()
    feeds = _hunyuan_feeds(spec, list(shim.latent))
    mask = torch.ones(1, spec.text_len)
    mask[0, -40:] = 0.0          # padded positions, as a real prompt produces

    _refuses(lambda: shim(**feeds, **{name: mask}),
             contains=("40 of", "trim", "rebuild"),
             what="a padded mask is refused and both remedies named")

    shim2, _ = _hunyuan_shim()
    ok = shim2(**feeds, **{name: torch.ones(1, spec.text_len)})
    assert tuple(ok.sample.shape) == shim2.latent
    print("[vid]   OK an all-ones mask is accepted, which is the built case")


def test_engine_transformer_refuses_unknown_and_missing_arguments():
    """An argument the engine cannot see changes the reference, not this one."""
    import torch

    shim, _ = _hunyuan_shim()
    feeds = _hunyuan_feeds(shim.spec, list(shim.latent))

    _refuses(lambda: shim(**feeds, guidance_scale=torch.ones(1)),
             contains=("unexpected argument", "guidance_scale"),
             what="an argument the engine cannot see is refused")

    short = {k: v for k, v in feeds.items() if k != "timestep"}
    _refuses(lambda: shim(**short), contains=("timestep",),
             what="a missing required input is refused")

    # None means absent: the pipelines pass mask=None where they have no mask.
    assert tuple(shim(**feeds, encoder_attention_mask=None).sample.shape) \
        == shim.latent
    # Control-flow kwargs are neither data nor a mismatch.
    assert shim(**feeds, attention_kwargs=None, return_dict=False)[0] is not None
    print("[vid]   OK None is absent, and control-flow kwargs pass through")


def test_engine_transformer_refuses_positional_calls():
    """The two architectures order their forward arguments differently."""
    shim, _ = _hunyuan_shim()
    feeds = _hunyuan_feeds(shim.spec, list(shim.latent))
    _refuses(lambda: shim(feeds["hidden_states"]), contains=("positional",),
             what="a positional call is refused")


def test_engine_transformer_refuses_a_different_envelope():
    """The frames axis is static by design, so a new shape needs a new plan."""
    import torch

    shim, _ = _hunyuan_shim()
    feeds = _hunyuan_feeds(shim.spec, list(shim.latent))
    feeds["hidden_states"] = torch.zeros(
        [1, shim.spec.latent_channels, 13, 12, 16], dtype=torch.float16)
    _refuses(lambda: shim(**feeds), contains=("built for",),
             what="a latent from another envelope is refused")


def test_engine_transformer_names_cfg_as_the_batch_cause():
    """A doubled batch is guidance, and the message should say so."""
    import torch

    shim, _ = _hunyuan_shim()
    feeds = _hunyuan_feeds(shim.spec, list(shim.latent))
    doubled = list(shim.latent)
    doubled[0] = 2
    feeds["hidden_states"] = torch.zeros(doubled, dtype=torch.float16)
    _refuses(lambda: shim(**feeds), contains=("guidance",),
             what="a doubled batch names classifier-free guidance")


def test_engine_transformer_pins_text_length_when_mask_free():
    """A mask-free graph cannot ignore a position, so its text length is a
    precondition - and the refusal must say padding is not a workaround."""
    shim, _ = _hunyuan_shim()
    spec = shim.spec
    feeds = _hunyuan_feeds(spec, list(shim.latent), text_len=spec.text_len - 37)
    _refuses(lambda: shim(**feeds),
             contains=(str(spec.text_len), "padding"),
             what="a mask-free plan pins its text length")


def test_engine_transformer_rejects_a_spec_the_plan_does_not_bind():
    """A plan built from another spec revision is caught at construction."""
    spec = HUNYUAN_15_720P
    latent = [1, spec.latent_channels, 9, 12, 16]
    engine = _FakeEngine(spec.transformer_inputs[:-1], latent)
    _refuses(lambda: EngineTransformer(engine, spec, {"latent": latent},
                                       device="cpu"),
             contains=("does not bind",),
             what="a plan missing a declared input is refused at construction")


def test_engine_transformer_config_reports_the_plans_envelope():
    """The pipelines read config before the first call, so it comes from the
    plan rather than from the model's capability."""
    shim, _ = _hunyuan_shim()
    assert shim.config.in_channels == shim.spec.latent_channels
    assert shim.config.latent_shape == shim.latent
    assert shim.config.precision == "fp8"
    assert shim.config.patch_size == tuple(shim.spec.patch_size)
    print("[vid]   OK config reports the plan's envelope, not the model's")


def test_engine_transformer_mask_tolerance_is_opt_in():
    """A caller who has measured that a padding is harmless says so in one place."""
    import torch

    spec = HUNYUAN_15_720P
    name = spec.neutralised_inputs[0]
    shim, _ = _hunyuan_shim(mask_tolerance=1.0)
    feeds = _hunyuan_feeds(spec, list(shim.latent))
    mask = torch.ones(1, spec.text_len)
    mask[0, -5:] = 0.0
    assert shim(**feeds, **{name: mask}).sample is not None
    print("[vid]   OK mask tolerance is opt-in and defaults to zero")


def test_engine_transformer_supports_the_cache_context_both_loops_use():
    """Verified against diffusers, not assumed.

    `inspect_transformer_call_site` read both denoising loops: Wan wraps the
    call in `current_model.cache_context("cond", step_index=..., sigma=...,
    num_inference_steps=...)` and Hunyuan in
    `self.transformer.cache_context(context_name)`. Without this the shim raises
    AttributeError on the first step, inside someone else's loop.
    """
    shim, _ = _hunyuan_shim()
    feeds = _hunyuan_feeds(shim.spec, list(shim.latent))

    # Hunyuan's form: one positional identifier.
    with shim.cache_context("pred_cond"):
        hunyuan = shim(**feeds)
    assert tuple(hunyuan.sample.shape) == shim.latent

    # Wan's form: a name plus three keywords.
    with shim.cache_context("cond", step_index=0, sigma=0.9,
                            num_inference_steps=40):
        wan = shim(**feeds)
    assert tuple(wan.sample.shape) == shim.latent
    print("[vid]   OK cache_context accepts both loops' call forms")


def test_engine_transformer_reports_an_unmodelled_attribute_clearly():
    """hasattr must still work, so this has to be an AttributeError."""
    shim, _ = _hunyuan_shim()
    assert not hasattr(shim, "enable_teacache"), \
        "FAIL: __getattr__ must raise AttributeError so hasattr reads it as absent"
    try:
        shim.enable_teacache
    except AttributeError as exc:
        assert "does not model" in str(exc) and shim.spec.name in str(exc), \
            f"FAIL: the message must name the shim and the model, got: {exc}"
        print("[vid]   OK an unmodelled attribute names the shim, not diffusers")
    else:
        raise AssertionError("FAIL: an unmodelled attribute must raise")


def test_engine_transformer_handles_both_masks_hunyuan_passes():
    """Hunyuan's loop passes encoder_attention_mask AND encoder_attention_mask_2
    through `**cond_kwargs`, so both must be verified, not just the first."""
    import torch

    spec = HUNYUAN_15_720P
    assert spec.neutralised_inputs == ("encoder_attention_mask",
                                       "encoder_attention_mask_2"), \
        f"FAIL: the call site passes two masks; spec says {spec.neutralised_inputs}"

    shim, _ = _hunyuan_shim()
    feeds = _hunyuan_feeds(spec, list(shim.latent))
    ones = torch.ones(1, spec.text_len)
    padded = torch.ones(1, spec.text_2_len)
    padded[0, -3:] = 0.0

    # The *second* mask being padded must be caught too.
    _refuses(lambda: shim(**feeds, encoder_attention_mask=ones,
                          encoder_attention_mask_2=padded),
             contains=("encoder_attention_mask_2", "3 of"),
             what="the second mask is verified as well as the first")

    both = shim(**feeds, encoder_attention_mask=ones,
                encoder_attention_mask_2=torch.ones(1, spec.text_2_len))
    assert tuple(both.sample.shape) == shim.latent
    print("[vid]   OK both conditioning masks are checked")


# --------------------------------------------------------------------------- #
# fuse_lightning: the guard against a LoRA that silently does not land
# --------------------------------------------------------------------------- #


class _FakeParam:
    """Enough of a tensor for weight_fingerprint, with a mutable value."""

    def __init__(self, value, ndim=2):
        self.value = float(value)
        self.ndim = ndim

    def detach(self):
        return self

    def float(self):
        return self

    def abs(self):
        return self

    def sum(self):
        return self.value

    def __float__(self):
        return self.value


class _FakeTransformer:
    def __init__(self, names, value=1.0):
        self._params = {n: _FakeParam(value) for n in names}

    def named_parameters(self):
        return list(self._params.items())


class _FakePipe:
    """A pipeline whose LoRA load either moves weights or silently does not."""

    def __init__(self, high, low, effective=True):
        self.transformer = high
        self.transformer_2 = low
        self.effective = effective
        self.loaded: list = []
        self.fused: list = []

    @staticmethod
    def lora_state_dict(repo, weight_name=None, **kw):
        return {f"{weight_name}.k{i}": i for i in range(3)}

    @staticmethod
    def load_lora_into_transformer(state, transformer, adapter_name=None, **kw):
        transformer._pending = state

    def fuse_lora(self, components=("transformer",), lora_scale=1.0, **kw):
        self.fused = list(components)
        if not self.effective:
            return
        for name in components:
            tf = getattr(self, name)
            for p in tf._params.values():
                p.value += 0.5 * lora_scale


def test_fuse_lightning_accepts_a_fuse_that_moves_weights():
    names = ["blocks.0.attn.to_q.weight", "blocks.0.ffn.net.weight"]
    pipe = _FakePipe(_FakeTransformer(names), _FakeTransformer(names),
                     effective=True)
    report = fuse_lightning(pipe, task="t2v")
    assert pipe.fused == ["transformer", "transformer_2"], \
        f"FAIL: both experts must be fused, got {pipe.fused}"
    for role in ("high_noise", "low_noise"):
        entry = report["experts"][role]
        assert entry["moved"] == entry["sampled"] == len(names), \
            f"FAIL: {role} should report every sampled weight moved, got {entry}"
        assert role in entry["weight_name"], \
            f"FAIL: {role} must load its OWN LoRA, got {entry['weight_name']}"
    print("[vid]   OK a landed fuse is accepted, one LoRA per expert")


def test_fuse_lightning_refuses_a_fuse_that_changes_nothing():
    """The failure this guard exists for.

    diffusers reports a LoRA key-format mismatch as a warning, so an unfused
    model renders correctly at 40 steps and only collapses at 4 - where the step
    count takes the blame. Caught at fuse time instead.
    """
    names = ["blocks.0.attn.to_q.weight"]
    pipe = _FakePipe(_FakeTransformer(names), _FakeTransformer(names),
                     effective=False)
    try:
        fuse_lightning(pipe, task="t2v")
    except RuntimeError as exc:
        message = str(exc)
        assert "did not land" in message, f"FAIL: unhelpful error {exc}"
        assert "40 steps" in message or "4" in message, \
            f"FAIL: the message should say why this is silent, got: {exc}"
        print("[vid]   OK a no-op fuse raises instead of rendering")
    else:
        raise AssertionError("FAIL: a fuse that moves nothing must raise")


def test_lightning_dirs_cover_both_tasks():
    """The gate needs T2V and I2V; both LoRA sets exist on the Apache-2.0 repo."""
    assert set(LIGHTNING_DIRS) == {"t2v", "i2v"}, LIGHTNING_DIRS
    assert LIGHTNING_REPO == "lightx2v/Wan2.2-Lightning"
    for task, subdir in LIGHTNING_DIRS.items():
        assert "A14B" in subdir and "4steps" in subdir, (task, subdir)
    print("[vid]   OK Lightning repo and per-task subdirs are pinned")


def test_fingerprint_sees_through_pefts_renaming():
    """The bug that made the guard cry wolf.

    A fused LoRA leaves the module wrapped, so `to_q.weight` becomes
    `to_q.base_layer.weight`. Comparing raw names before and after found no
    overlap and read a working fuse as a no-op, which cost two diagnostic runs
    and a wrong diagnosis blaming the LoRA.
    """
    plain = _FakeTransformer(["blocks.0.attn1.to_q.weight"])
    before = weight_fingerprint(plain)

    # After PEFT wraps and merges: the base weight is renamed and moved, and the
    # adapter's own tensors now exist alongside it.
    wrapped = _FakeTransformer([])
    wrapped._params = {
        "blocks.0.attn1.to_q.base_layer.weight": _FakeParam(1.5),
        "blocks.0.attn1.to_q.lora_A.default.weight": _FakeParam(99.0),
        "blocks.0.attn1.to_q.lora_B.default.weight": _FakeParam(99.0),
    }
    after = weight_fingerprint(wrapped)

    assert set(before) == set(after) == {"blocks.0.attn1.to_q.weight"}, \
        f"FAIL: names must normalise to the same key, got {set(before)} vs {set(after)}"
    assert after != before, "FAIL: the merged weight moved and should register"
    print("[vid]   OK the fingerprint normalises PEFT's wrapper names")


def test_fingerprint_ignores_the_adapters_own_tensors():
    """lora_A/lora_B exist only after the load, so counting them would make any
    load look effective whether or not it merged into the base weights."""
    wrapped = _FakeTransformer([])
    wrapped._params = {
        "blocks.0.attn1.to_q.lora_A.default.weight": _FakeParam(7.0),
        "blocks.0.attn1.to_q.lora_B.default.weight": _FakeParam(7.0),
    }
    assert weight_fingerprint(wrapped) == {}, \
        "FAIL: adapter tensors must not be sampled"
    print("[vid]   OK adapter tensors are excluded from the fingerprint")


if __name__ == "__main__":
    test_specs_reproduce_the_measured_token_counts()
    test_latent_geometry_not_just_the_token_count()
    test_neutralised_inputs_are_required_and_deliberately_unbound()
    test_the_1985_text_positions_are_accounted_for_stream_by_stream()
    test_trim_reads_the_mask_position_off_the_signature()
    test_hunyuan_joint_sequence_matches_the_mask_phase_2_found()
    test_frames_axis_is_quadratic_and_text_axis_is_not()
    test_frame_count_off_the_lattice_raises_with_the_nearest_valid_ones()
    test_odd_resolution_raises_rather_than_rounding()
    test_dims_json_is_written_before_anything_and_is_readable()
    test_only_the_model_with_a_mask_needs_a_dynamic_axis()
    test_only_wan_is_moe()
    test_profiles_pin_the_latent_and_open_only_the_text()
    test_dynamic_text_axis_is_built_for_both_exporters()
    test_expected_keep_count_is_counted_not_guessed()
    test_model_dtype_counts_rather_than_taking_the_first()
    test_type_promotion_picks_the_op_not_whatever_dispatched_first()
    test_graph_keep_list_prices_the_keep_list_on_the_graph()
    test_graph_keep_list_refuses_what_it_cannot_exclude()
    test_graph_keep_list_counts_only_what_a_gemm_consumes()
    test_fp8_graph_inspection_is_the_acceptance_gate()
    test_calibration_arrays_pick_the_widest_trajectory_not_the_first()
    test_plan_size_gate_reproduces_both_measured_flux_plans()
    test_spec_gate_rejects_a_keep_list_that_names_a_container()
    test_attention_matmuls_survive_the_transpose_an_unoptimised_export_adds()
    test_fold_split_to_sequence_takes_arity_from_the_split_not_the_readers()
    test_inline_constant_nodes_is_an_identity_tensorrt_needs()
    test_canonicalise_keeps_every_parameter_name()
    test_recover_weight_names_matches_by_content_and_reports_ambiguity()
    test_insert_fp8_qdq_wraps_both_operands_and_obeys_the_keep_list()
    test_demote_fp32_retypes_declarations_and_leaves_stash_type_alone()
    test_demote_fp32_converts_external_weights_rather_than_leaving_a_mix()
    test_engine_transformer_maps_inputs_by_name()
    test_engine_transformer_refuses_a_padded_mask()
    test_engine_transformer_refuses_unknown_and_missing_arguments()
    test_engine_transformer_refuses_positional_calls()
    test_engine_transformer_refuses_a_different_envelope()
    test_engine_transformer_names_cfg_as_the_batch_cause()
    test_engine_transformer_pins_text_length_when_mask_free()
    test_engine_transformer_rejects_a_spec_the_plan_does_not_bind()
    test_engine_transformer_config_reports_the_plans_envelope()
    test_engine_transformer_mask_tolerance_is_opt_in()
    test_engine_transformer_supports_the_cache_context_both_loops_use()
    test_engine_transformer_reports_an_unmodelled_attribute_clearly()
    test_engine_transformer_handles_both_masks_hunyuan_passes()
    test_fuse_lightning_accepts_a_fuse_that_moves_weights()
    test_fuse_lightning_refuses_a_fuse_that_changes_nothing()
    test_lightning_dirs_cover_both_tasks()
    test_fingerprint_sees_through_pefts_renaming()
    test_fingerprint_ignores_the_adapters_own_tensors()
    print("\nALL VIDEO ENGINE SHAPE TESTS PASSED")

