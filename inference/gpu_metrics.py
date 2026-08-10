"""GPU telemetry in DCGM exposition format, rendered from NVML.

AIPerf collects GPU telemetry by scraping a DCGM exporter over HTTP. Modal does
not run one for your container and its GPU metrics stay in their dashboard, so a
benchmark run comes back with "No GPU telemetry data collected". What Modal *does*
give you is NVML inside the container. This module renders the same Prometheus
exposition format a DCGM exporter would, straight from `pynvml`, so AIPerf can
scrape the serving container itself::

    python3 serverless/bench_aiperf.py --url $URL --gpu-telemetry

Only the fields AIPerf's parser actually maps are emitted -- its
``DCGM_TO_FIELD_MAPPING`` in ``aiperf/gpu_telemetry/constants.py``. Two of those
(``DCGM_FI_PROF_SM_ACTIVE``, ``DCGM_FI_DEV_XID_ERRORS``) have no NVML equivalent
worth the complexity and are left out rather than faked: a metric that is missing
should read as missing, not as a confident zero.

Units matter, because AIPerf rescales on the way in and a wrong unit here is a
plausible-looking wrong number there:

    POWER_USAGE                W     (NVML gives milliwatts)
    TOTAL_ENERGY_CONSUMPTION   mJ    (AIPerf x1e-9 -> MJ)
    FB_USED                    MiB   (AIPerf x1.048576e-3 -> GB)
    GPU_UTIL / MEM_COPY_UTIL   %
    GPU_TEMP                   C
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger("studio.gpu_metrics")

# name -> HELP text, matching what a real dcgm-exporter publishes.
_HELP = {
    "DCGM_FI_DEV_GPU_UTIL": "GPU utilization (in %).",
    "DCGM_FI_DEV_MEM_COPY_UTIL": "Memory copy utilization (in %).",
    "DCGM_FI_DEV_POWER_USAGE": "Power draw (in W).",
    "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION": "Total energy consumption since boot (in mJ).",
    "DCGM_FI_DEV_FB_USED": "Framebuffer memory used (in MiB).",
    "DCGM_FI_DEV_GPU_TEMP": "GPU temperature (in C).",
    "DCGM_FI_DEV_ENC_UTIL": "Encoder utilization (in %).",
    "DCGM_FI_DEV_DEC_UTIL": "Decoder utilization (in %).",
}

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


@dataclass
class GpuSample:
    """One GPU's labels + metric values, decoupled from NVML so it can be built
    by hand in tests."""

    index: int
    model: str
    uuid: str
    pci_bus_id: str
    metrics: dict[str, float] = field(default_factory=dict)


def _escape(value: str) -> str:
    """Prometheus label-value escaping (backslash, quote, newline)."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render(samples: list[GpuSample], hostname: str = "modal") -> str:
    """Render samples as a DCGM-style Prometheus exposition document.

    Grouped by metric family (HELP/TYPE then one line per GPU), which is the
    layout dcgm-exporter produces and what AIPerf's prometheus_client parser
    reads. The ``gpu`` label is the one AIPerf requires -- a sample without it is
    dropped -- and the rest populate its GPU metadata block.
    """
    names: list[str] = []
    for sample in samples:
        for name in sample.metrics:
            if name not in names:
                names.append(name)

    lines: list[str] = []
    for name in names:
        lines.append(f"# HELP {name} {_HELP.get(name, name)}")
        lines.append(f"# TYPE {name} gauge")
        for sample in samples:
            if name not in sample.metrics:
                continue
            labels = (
                f'gpu="{sample.index}",'
                f'UUID="{_escape(sample.uuid)}",'
                f'pci_bus_id="{_escape(sample.pci_bus_id)}",'
                f'device="nvidia{sample.index}",'
                f'modelName="{_escape(sample.model)}",'
                f'Hostname="{_escape(hostname)}"'
            )
            lines.append(f"{name}{{{labels}}} {float(sample.metrics[name]):.2f}")
    return "\n".join(lines) + "\n" if lines else ""


def _text(value) -> str:
    """nvidia-ml-py returns str on modern versions and bytes on older ones."""
    return value.decode() if isinstance(value, bytes) else str(value)


def collect() -> list[GpuSample]:
    """Read every visible GPU through NVML.

    Each metric is read independently: NVML raises for anything the device or
    driver does not support (energy counters on older cards, encoder utilization
    on some SKUs), and one unsupported field must not cost us the whole scrape.

    Raises:
        RuntimeError: pynvml is missing or NVML will not initialise -- i.e. no
            GPU here, which the caller turns into a 503.
    """
    try:
        import pynvml
    except ImportError as exc:
        raise RuntimeError("pynvml is not installed") from exc

    try:
        pynvml.nvmlInit()
    except Exception as exc:  # NVMLError, or a driver mismatch surfacing as OSError
        raise RuntimeError(f"NVML unavailable: {exc}") from None

    samples: list[GpuSample] = []
    for index in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        sample = GpuSample(
            index=index,
            model=_probe(lambda: _text(pynvml.nvmlDeviceGetName(handle))) or "unknown",
            uuid=_probe(lambda: _text(pynvml.nvmlDeviceGetUUID(handle))) or "",
            pci_bus_id=_probe(lambda: _text(pynvml.nvmlDeviceGetPciInfo(handle).busId)) or "",
        )

        util = _probe(lambda: pynvml.nvmlDeviceGetUtilizationRates(handle))
        if util is not None:
            sample.metrics["DCGM_FI_DEV_GPU_UTIL"] = float(util.gpu)
            sample.metrics["DCGM_FI_DEV_MEM_COPY_UTIL"] = float(util.memory)

        power_mw = _probe(lambda: pynvml.nvmlDeviceGetPowerUsage(handle))
        if power_mw is not None:
            sample.metrics["DCGM_FI_DEV_POWER_USAGE"] = power_mw / 1000.0   # mW -> W

        energy_mj = _probe(lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
        if energy_mj is not None:
            sample.metrics["DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION"] = float(energy_mj)

        mem = _probe(lambda: pynvml.nvmlDeviceGetMemoryInfo(handle))
        if mem is not None:
            sample.metrics["DCGM_FI_DEV_FB_USED"] = mem.used / (1024.0 * 1024.0)  # B -> MiB

        temp = _probe(lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        if temp is not None:
            sample.metrics["DCGM_FI_DEV_GPU_TEMP"] = float(temp)

        enc = _probe(lambda: pynvml.nvmlDeviceGetEncoderUtilization(handle))
        if enc is not None:
            sample.metrics["DCGM_FI_DEV_ENC_UTIL"] = float(enc[0])

        dec = _probe(lambda: pynvml.nvmlDeviceGetDecoderUtilization(handle))
        if dec is not None:
            sample.metrics["DCGM_FI_DEV_DEC_UTIL"] = float(dec[0])

        samples.append(sample)
    return samples


def _probe(read):
    """Run one NVML read, returning None if the driver does not support it."""
    try:
        return read()
    except Exception:  # noqa: BLE001 - any NVML failure means "this field is unavailable"
        return None
