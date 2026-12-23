import logging
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


def is_rocm(device):
    # PyTorch exposes HIP GPUs through the cuda device namespace.
    return device.type == "cuda" and bool(torch.version.hip)


def enable_rocm_flash_attn(device, dtype):
    """Load the bundled FP16 decode backend only for the supported GPU."""
    setting = os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE")
    if dtype != torch.float16 or setting not in (None, "TRUE"):
        return False

    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    package_dir = Path(sys.prefix) / "optional" / "fa-triton-hx470"
    if os.name == "nt" and arch == "gfx1150" and (package_dir / "flash_attn" / "__init__.py").is_file():
        # Respect an explicitly selected package on PYTHONPATH. Avoid a system-wide .pth.
        if str(package_dir) not in sys.path:
            sys.path.append(str(package_dir))
        os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    elif setting is None:
        return False

    try:
        import flash_attn
        from flash_attn.flash_attn_interface import USE_TRITON_ROCM
    except (ImportError, OSError) as exc:
        logging.warning("FlashAttention AMD Triton unavailable: %s", exc)
        return False
    if not USE_TRITON_ROCM or not callable(getattr(flash_attn, "flash_attn_with_kvcache", None)):
        return False
    logging.info("GPT attention: FlashAttention AMD Triton (%s)", flash_attn.__file__)
    return True


def get_cuda_device_info(idx: int):
    """获取 CUDA 或 ROCm 设备信息"""
    if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
        return None

    try:
        props = torch.cuda.get_device_properties(idx)
    except Exception:
        return None

    device = torch.device(f"cuda:{idx}")
    mem_gb = props.total_memory / (1024**3)
    if is_rocm(device):
        logging.info("ROCm GPU %s: %s (%s)", idx, props.name, props.gcnArchName)
        # SM versions only rank NVIDIA cards. Prefer more memory on HIP.
        return device, torch.float16, 0.0, mem_gb

    name = props.name
    major, minor = props.major, props.minor
    sm_version = major + minor / 10.0
    if sm_version < 5.3:
        return None

    # 针对旧架构或特殊系列强制使用 float32
    is_16_series = (major == 7 and minor == 5) and ("16" in name)
    if sm_version == 6.1 or is_16_series:
        return device, torch.float32, sm_version, mem_gb

    # 针对 Volta (sm 7.0) 和 Turing (sm 7.5，除16系列外) 及以上架构使用 float16
    if sm_version >= 7.0:
        return device, torch.float16, sm_version, mem_gb

    # 其他情况兜底使用 float32
    return device, torch.float32, sm_version, mem_gb

def get_mps_device_info():
    """获取 Apple Silicon MPS 设备信息"""
    if not torch.backends.mps.is_available():
        return None

    try:
        # MPS 设备
        device = torch.device("mps")
        # Apple Silicon 上 MPS 使用 float32 更稳定
        # 虽然 MPS 支持 float16，但在某些模型上可能有精度问题
        return device, torch.float32, 0.0, 0.0  # sm_version 和 mem_gb 对 MPS 不适用
    except Exception:
        return None

def choose_attention_backend(batch=1, heads=8, seq=128, head_dim=64, dtype=torch.float16):
    if is_rocm(device):
        # The decoder needs masked SDPA. Keep math available for unsupported shapes.
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        if os.name == "nt" and arch == "gfx1150":
            enabled = os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
            if enabled == "0":
                logging.info("ROCm SDPA: MATH")
                return SDPBackend.MATH
        logging.info("ROCm SDPA: EFFICIENT_ATTENTION with MATH fallback")
        return [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    if not torch.cuda.is_available():
        logging.info("SDPBackend: MATH")
        return SDPBackend.MATH

    k = torch.randn(batch, heads, seq, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(batch, heads, seq, head_dim, device="cuda", dtype=dtype)

    probes = []
    for q_len in (seq, 1):
        q = torch.randn(batch, heads, q_len, head_dim, device="cuda", dtype=dtype)
        mask = torch.zeros(batch, heads, q_len, seq, device="cuda", dtype=torch.bool)
        probes.append((q, mask))

    def is_usable(backend):
        try:
            for q, mask in probes:
                with sdpa_kernel(backend):
                    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return True
        except Exception:
            return False

    if is_usable(SDPBackend.CUDNN_ATTENTION):
        logging.info("SDPBackend: CUDNN_ATTENTION")
        return SDPBackend.CUDNN_ATTENTION
    elif is_usable(SDPBackend.EFFICIENT_ATTENTION):
        logging.info("SDPBackend: EFFICIENT_ATTENTION")
        return SDPBackend.EFFICIENT_ATTENTION
    else:
        logging.info("SDPBackend: MATH")
        return SDPBackend.MATH


# 检测设备类型和配置
device = None
dtype = None

# 优先尝试 CUDA
if torch.cuda.is_available():
    GPU_COUNT = torch.cuda.device_count()
    available_devices = []
    for i in range(GPU_COUNT):
        info = get_cuda_device_info(i)
        if info is not None:
            available_devices.append(info)

    if available_devices:
        best_info = max(available_devices, key=lambda x: (x[2], x[3]))
        device = best_info[0]
        dtype = best_info[1]

# 如果没有 CUDA，尝试 MPS (Apple Silicon)
if device is None:
    mps_info = get_mps_device_info()
    if mps_info is not None:
        device = mps_info[0]
        dtype = torch.float32  # MPS 使用 float32

# 如果没有可用的 GPU，使用 CPU
if device is None:
    device = torch.device("cpu")
    dtype = torch.float32  # CPU 使用 float32


def asr_model_kwargs(use_flash_attn=False):
    """Match the TTS device and reserve Qwen's CUDA extension for supported NVIDIA GPUs."""
    kwargs = {"device_map": str(device), "dtype": dtype}
    if device.type == "cuda" and not torch.version.hip and torch.cuda.get_device_capability(device)[0] >= 8:
        kwargs["dtype"] = torch.bfloat16
        if use_flash_attn:
            from transformers.utils import is_flash_attn_2_available
            if is_flash_attn_2_available():
                kwargs["attn_implementation"] = "flash_attention_2"
    return kwargs


class Config:
    def __init__(self):
        self.dtype = dtype
        self.device = device

        self.use_flash_attn = not bool(torch.version.hip)
        self.use_torch_compile = False

        self.gpt_cache = None
        self.sovits_cache = None

        self.cnroberta = None


class GlobalConfig:
    def __init__(self):
        self.models_dir = None

        self.use_jieba_fast = None

        self.chinese_g2p = None
        self.japanese_g2p = None
        self.english_g2p = None

global_config = GlobalConfig()

SDPBACKEND = choose_attention_backend()
