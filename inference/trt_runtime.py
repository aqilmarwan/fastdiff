"""TensorRT execution primitives for the serving plane.

This is the HF-free replacement for the diffusers runtime: the heavy forward
passes (text encoders, UNet, VAE decoder) run as prebuilt TensorRT engines, and
the scheduler is a vendored Euler-discrete implementation so there is no
`diffusers` dependency at serving time. The only third-party pieces kept are
`torch` (numeric framework + device buffers) and `transformers.CLIPTokenizer`,
which we load from the bundled vocab/merges files -- no Hugging Face Hub access,
no HF token.

Nothing here imports at module load beyond torch-free stdlib; `torch`,
`tensorrt`, and `transformers` are imported lazily so the demo plane and CI stay
GPU/HF-free.

NOTE: the TRT execution and Euler math are exercised only on a real GPU with real
engines. They are written to the TensorRT 10 API and the diffusers Euler defaults
but must be validated on-device before production.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # type-only; never imported at runtime on the demo plane
    import torch

log = logging.getLogger("studio.trt")

# Engine bundle layout (one directory per variant, fetched from S3 to ENGINE_DIR):
#   <id>/text_encoder.plan   text_encoder_2.plan   unet.plan   vae_decoder.plan
#   <id>/tokenizer/          tokenizer_2/          metadata.json
ENGINE_FILES = ("text_encoder", "text_encoder_2", "unet", "vae_decoder")


# --------------------------------------------------------------------------- #
# TensorRT engine wrapper
# --------------------------------------------------------------------------- #


class TRTEngine:
    """One deserialized TensorRT engine + execution context.

    ``infer`` binds torch CUDA tensors directly (via ``data_ptr``), runs on the
    current CUDA stream, and returns freshly allocated output tensors.
    """

    _LOGGER = None  # a single shared trt.Logger

    def __init__(self, plan_path: Path, scratch=None, create_contexts: bool = True):
        import tensorrt as trt

        if TRTEngine._LOGGER is None:
            TRTEngine._LOGGER = trt.Logger(trt.Logger.WARNING)

        runtime = trt.Runtime(TRTEngine._LOGGER)
        self.engine = runtime.deserialize_cuda_engine(plan_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TRT engine: {plan_path}")
        self._trt = trt
        self.plan_path = plan_path
        self.inputs = [n for n in self._tensor_names() if self._is_input(n)]
        self.outputs = [n for n in self._tensor_names() if not self._is_input(n)]
        # Activation scratch this engine needs, which is NOT the plan's size and
        # for a video transformer is far larger: a 27.3 GB Wan plan at 75,600
        # tokens asks for 67.8 GB. Exposed so a caller can size a shared buffer
        # before paying for a second context.
        self.device_memory_bytes = int(self.engine.device_memory_size_v2)
        self.contexts: list = []
        self._scratch = None
        self._profile_for: dict = {}
        if create_contexts:
            self.bind_scratch(scratch)

    @property
    def context(self):
        """The first context, or a clear error if none were created yet."""
        if not self.contexts:
            raise RuntimeError(
                f"{getattr(self.plan_path, 'name', self.plan_path)}: no "
                f"execution context yet. This engine was built with "
                f"create_contexts=False; call bind_scratch() before infer().")
        return self.contexts[0]

    def bind_scratch(self, scratch=None) -> None:
        """Create this engine's execution contexts, optionally on a shared buffer.

        `scratch` is a CUDA uint8 tensor to use as activation memory instead of
        letting TensorRT allocate per context. Two engines may share one buffer
        **only** if they never execute concurrently; for Wan 2.2's two experts
        that holds by construction, since the denoising loop picks one per step
        by timestep and synchronises before moving on.

        Sharing is not an optimisation here, it is the difference between
        running and not: two Wan experts resident at 720p need 2x27.3 GB of
        weights plus 2x67.8 GB of scratch, which is ~190 GB on a 141 GB card.
        One shared buffer brings it to ~122 GB.
        """
        # Validated before anything else is read: a buffer sized from the
        # smaller of two engines is not an error TensorRT reports - it is given
        # a pointer and a length, and too short a length corrupts silently.
        if scratch is not None and scratch.numel() < self.device_memory_bytes:
            raise ValueError(
                f"shared scratch is {scratch.numel()} bytes but this engine "
                f"needs {self.device_memory_bytes}. Size the buffer from the "
                f"largest engine that will share it.")

        import torch

        trt = self._trt

        profiles = self.engine.num_optimization_profiles
        # One execution context per optimization profile. SDXL engines carry one
        # static profile per served shape (pipelines/build_engines.py,
        # SDXL_SIZES); a context is bound to one profile, so each gets its own,
        # and they share one scratch buffer -- generations run one at a time
        # (the service's lock), so they never use it at once.
        if profiles == 1 and scratch is None:
            self.contexts = [self._require_context(
                self.engine.create_execution_context(), 0)]
            self.context_scratch_shared = False
            return

        strategy = trt.ExecutionContextAllocationStrategy.USER_MANAGED
        if scratch is None:
            scratch = torch.empty(self.device_memory_bytes, dtype=torch.uint8,
                                  device="cuda")
            self._scratch = scratch          # owned here, so keep it alive
            self.context_scratch_shared = False
        else:
            self._scratch = scratch          # borrowed; caller keeps it alive
            self.context_scratch_shared = True
        stream = torch.cuda.current_stream().cuda_stream
        self.contexts = []
        for index in range(profiles):
            context = self._require_context(
                self.engine.create_execution_context(strategy), index)
            if profiles > 1:
                context.set_optimization_profile_async(index, stream)
            context.set_device_memory(scratch.data_ptr(), scratch.numel())
            self.contexts.append(context)
        torch.cuda.current_stream().synchronize()

    def _require_context(self, context, index: int):
        """A context, or an error that names the reason it is almost always None.

        `create_execution_context` returns None rather than raising when it
        cannot allocate, and an unchecked None surfaces much later as
        `'NoneType' object has no attribute 'set_input_shape'` -- which names
        neither memory nor this engine. That is exactly how a 67.8 GB scratch
        allocation on a card already holding another engine presented itself.
        """
        if context is None:
            import torch

            free, total = (torch.cuda.mem_get_info()
                           if torch.cuda.is_available() else (0, 0))
            raise RuntimeError(
                f"{getattr(self.plan_path, 'name', self.plan_path)}: TensorRT "
                f"returned no execution context for profile {index}. It needs "
                f"{self.device_memory_bytes / (1 << 30):.1f} GiB of activation "
                f"scratch and the card has "
                f"{free / (1 << 30):.1f} GiB free of "
                f"{total / (1 << 30):.1f} GiB. If another engine is already "
                f"resident and the two never run at the same time, load them "
                f"with load_engines_sharing_scratch() so one buffer serves "
                f"both.")
        return context

    def close(self) -> None:
        """Release this engine's device memory, deterministically.

        Dropping the last Python reference is not enough in practice. The
        execution contexts hold the device-memory pointer, the deserialized
        engine holds the weights, and both are pybind objects whose lifetime is
        not tied to a `dict.clear()` the way a pure-Python object's would be. A
        `gc.collect()` after clearing the containers left 111.6 GiB of a 139.8
        GiB card in use, and the VAE decode then had 249 MB to work in.

        Order matters: contexts first, then the engine, then the scratch. A
        context outliving the buffer it points into is a use-after-free that
        TensorRT will not warn about.
        """
        self.contexts = []
        self._profile_for = {}
        self.engine = None
        # Only if this engine owns it. A shared buffer belongs to whoever
        # allocated it, and releasing it here while a sibling engine still has
        # contexts bound to it is precisely the use-after-free above.
        if not getattr(self, "context_scratch_shared", False):
            self._scratch = None

    def _context_for(self, shapes: "dict[str, tuple]"):
        """The context whose profile admits every input shape (cached by shape)."""
        if len(self.contexts) == 1:
            return self.contexts[0]
        key = tuple(sorted(shapes.items()))
        if key not in self._profile_for:
            for index, context in enumerate(self.contexts):
                fits = True
                for name, shape in shapes.items():
                    lo, _, hi = self.engine.get_tensor_profile_shape(name, index)
                    if len(lo) != len(shape) or any(not (a <= d <= b) for a, d, b in zip(lo, shape, hi)):
                        fits = False
                        break
                if fits:
                    self._profile_for[key] = context
                    break
            else:
                raise ValueError(f"no optimization profile admits these shapes: {shapes}")
        return self._profile_for[key]

    def _tensor_names(self):
        return [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]

    def _is_input(self, name: str) -> bool:
        return self.engine.get_tensor_mode(name) == self._trt.TensorIOMode.INPUT

    def infer(self, feeds: "dict[str, torch.Tensor]") -> "dict[str, torch.Tensor]":
        import torch

        stream = torch.cuda.current_stream().cuda_stream

        # Keep every bound input tensor alive until AFTER execute. `.contiguous()` may
        # return a fresh tensor; if only its .data_ptr() is bound and the Python object
        # is not referenced, it can be freed before execute_async_v3 runs -- TRT then
        # reads freed VRAM and the output is intermittently NaN (an occasional black
        # image). Holding the references pins the memory for the launch.
        pinned = []
        context = self._context_for({name: tuple(feeds[name].shape) for name in self.inputs})
        for name in self.inputs:
            # Cast each input to the binding's expected dtype before binding (defensive:
            # a wrong-dtype tensor makes TRT reinterpret raw bytes -> garbage). Cheap
            # no-op when the dtype already matches.
            # Device as well as dtype. A feed that is accidentally on the host --
            # a scheduler returning Python floats, a constant built without
            # device= -- binds fine and then faults inside the engine as an
            # illegal memory access naming nothing. Same reasoning as the dtype
            # cast beside it: make the one choke point enforce what the engine
            # requires, rather than trusting every call site to remember.
            want = _torch_dtype(self.engine.get_tensor_dtype(name), torch)
            t = feeds[name].to(device="cuda", dtype=want).contiguous()
            pinned.append(t)
            # Checked, not assumed. These engines carry static profiles, so a feed
            # of the wrong length is rejected here -- and an unchecked rejection
            # leaves the binding at its old shape, which the engine then reads past
            # into an illegal memory access with no clue which input was wrong.
            if not context.set_input_shape(name, tuple(t.shape)):
                want = tuple(self.engine.get_tensor_shape(name))
                raise ValueError(
                    f"engine rejected shape {tuple(t.shape)} for input '{name}' "
                    f"(the engine declares {want}). These engines are built for one "
                    f"fixed shape per input; feeding another is a build/serving "
                    f"mismatch, not something TensorRT can adapt to."
                )
            context.set_tensor_address(name, t.data_ptr())

        results: dict[str, torch.Tensor] = {}
        for name in self.outputs:
            shape = tuple(context.get_tensor_shape(name))
            dtype = _torch_dtype(self.engine.get_tensor_dtype(name), torch)
            out = torch.empty(shape, dtype=dtype, device="cuda")
            results[name] = out
            context.set_tensor_address(name, out.data_ptr())

        if not context.execute_async_v3(stream):
            raise RuntimeError("TRT execute_async_v3 failed")
        torch.cuda.current_stream().synchronize()
        return results


def load_engines_sharing_scratch(plan_paths, labels=None) -> dict:
    """Several engines on one activation buffer, for engines that never overlap.

    Returns {label: TRTEngine}, labelled by the caller or by plan stem.

    The sizing has to happen between deserialization and context creation,
    which is why `TRTEngine` takes `create_contexts=False`: the required scratch
    is a property of the built engine, so it cannot be known before loading, and
    allocating per engine is what fails. Load all of them, take the maximum,
    allocate once, then hand the same buffer to each.

    The safety condition is the caller's to guarantee: these engines must never
    execute concurrently. Wan 2.2's two experts satisfy it by construction - the
    denoising loop selects one per step by timestep and synchronises before the
    next - and the same reasoning already licenses one buffer across an engine's
    own profiles.
    """
    import torch

    paths = list(plan_paths)
    if labels is None:
        labels = [getattr(p, "stem", str(p)) for p in paths]
    if len(labels) != len(paths):
        raise ValueError(f"{len(labels)} labels for {len(paths)} plans")

    engines = [TRTEngine(path, create_contexts=False) for path in paths]
    need = max(e.device_memory_bytes for e in engines)
    log.info("sharing one %.1f GiB activation buffer across %d engines (%s)",
             need / (1 << 30), len(engines),
             ", ".join(f"{label}:{e.device_memory_bytes / (1 << 30):.1f}GiB"
                       for label, e in zip(labels, engines)))
    scratch = torch.empty(need, dtype=torch.uint8, device="cuda")
    for engine in engines:
        engine.bind_scratch(scratch)
    # The buffer is referenced by every engine's `_scratch`, so it outlives this
    # function as long as any engine does. Returned in the mapping's order.
    return dict(zip(labels, engines))


def free_engines(engines, label: str = "") -> dict:
    """Close every engine and report what the card actually gave back.

    Reported rather than assumed, because the first attempt assumed it:
    clearing the containers and calling `gc.collect()` left 111.6 GiB in use on
    a 139.8 GiB card, and the next allocation failed somewhere unrelated with a
    message about 344 MB. A free that is not measured is not a free.

    `engines` is the mapping from `load_engines_sharing_scratch`; it is emptied.
    """
    import gc

    import torch

    have_cuda = torch.cuda.is_available()
    before = torch.cuda.mem_get_info()[0] if have_cuda else 0
    # Hold the shared buffer until every context pointing into it is gone, then
    # drop it exactly once.
    shared = None
    for engine in engines.values():
        if getattr(engine, "context_scratch_shared", False):
            shared = engine._scratch
            engine._scratch = None
        engine.close()
    engines.clear()
    shared = None
    del shared
    gc.collect()
    if have_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    after = torch.cuda.mem_get_info()[0] if have_cuda else 0
    report = {"freed_gib": round((after - before) / (1 << 30), 1),
              "free_gib": round(after / (1 << 30), 1)}
    log.info("%sreleased %.1f GiB, %.1f GiB now free",
             f"{label}: " if label else "", report["freed_gib"],
             report["free_gib"])
    return report


def _torch_dtype(trt_dtype, torch):
    """The torch dtype for a TensorRT binding. Raises on anything unmapped.

    `TRTEngine.infer` casts every feed to its binding's dtype and allocates outputs
    with it, so a wrong answer here does not raise -- it makes TensorRT reinterpret
    raw bytes. That is precisely how the INT8 UNet came to render solid black: an
    fp32 latent bound to an fp16 input is silent garbage, not an error.

    This used to default to fp16 for anything unmapped, which turned every new dtype
    into that same silent corruption. It raises instead. Confirmed safe for the
    engines in production first: `modal run serverless/modal_diag.py::diag_dtypes`
    reports every binding of fp16-base and int8-base as FLOAT, HALF or INT32, so
    nothing was relying on the old default.

    BF16 is the one that matters next -- FLUX is bf16-native. getattr guards the
    members that do not exist on older TensorRT or torch builds.
    """
    import tensorrt as trt

    mapping = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT8: torch.int8,
    }
    for trt_name, torch_name in (("BF16", "bfloat16"), ("INT64", "int64"),
                                 ("BOOL", "bool"), ("FP8", "float8_e4m3fn")):
        member = getattr(trt.DataType, trt_name, None)
        dtype = getattr(torch, torch_name, None)
        if member is not None and dtype is not None:
            mapping[member] = dtype

    try:
        return mapping[trt_dtype]
    except KeyError:
        raise NotImplementedError(
            f"no torch dtype mapped for TensorRT binding dtype {trt_dtype!r}. "
            f"Add it to _torch_dtype rather than letting it fall back -- an "
            f"unmapped dtype silently reinterprets the tensor's bytes."
        ) from None


# --------------------------------------------------------------------------- #
# Vendored Euler-discrete scheduler (SDXL defaults, no diffusers)
# --------------------------------------------------------------------------- #


class EulerScheduler:
    """Euler-discrete scheduler matching diffusers' SDXL defaults.

    scaled_linear betas, 1000 train steps, epsilon prediction. Enough for the
    serving loop; training-time features are intentionally omitted.
    """

    def __init__(self, num_train_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012):
        import torch

        betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self._train_sigmas = ((1 - alphas_cumprod) / alphas_cumprod) ** 0.5
        self.num_train_timesteps = num_train_timesteps
        self.sigmas = None
        self.timesteps = None

    def set_timesteps(self, steps: int, device: str = "cuda"):
        import torch

        idx = torch.linspace(0, self.num_train_timesteps - 1, steps).flip(0)
        low = idx.floor().long()
        high = idx.ceil().long()
        frac = idx - idx.floor()
        sigmas = (1 - frac) * self._train_sigmas[low] + frac * self._train_sigmas[high]
        self.sigmas = torch.cat([sigmas, torch.zeros(1)]).to(device)
        self.timesteps = (idx * 1.0).to(device)  # continuous t passed to the UNet
        return self.timesteps

    @property
    def init_noise_sigma(self) -> float:
        return float(self.sigmas.max()) if self.sigmas is not None else float(self._train_sigmas.max())

    def scale_model_input(self, sample, step_index: int):
        sigma = self.sigmas[step_index]
        return sample / ((sigma**2 + 1) ** 0.5)

    def step(self, model_output, step_index: int, sample):
        """One Euler update. model_output is the epsilon prediction."""
        sigma = self.sigmas[step_index]
        pred_original = sample - sigma * model_output
        derivative = (sample - pred_original) / sigma
        dt = self.sigmas[step_index + 1] - sigma
        return sample + derivative * dt


# --------------------------------------------------------------------------- #
# Tokenizers (transformers, loaded offline from the bundle)
# --------------------------------------------------------------------------- #


def load_tokenizers(bundle_dir: Path):
    """Load the two CLIP tokenizers from bundled files -- offline, no HF Hub."""
    from transformers import CLIPTokenizer

    tok1 = CLIPTokenizer.from_pretrained(str(bundle_dir / "tokenizer"), local_files_only=True)
    tok2 = CLIPTokenizer.from_pretrained(str(bundle_dir / "tokenizer_2"), local_files_only=True)
    return tok1, tok2
