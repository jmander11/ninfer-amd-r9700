"""Calibration-free routed-expert encoding of `qwen4-35b-a3b/nvfp4-fp8` from the BF16 checkpoint.

Per matrix (one expert's fused gate|up or its down), compute the FP32 divisor and its
FP32 reciprocal multiplier. Search the 126 positive finite E4M3FN scale words per group
of 16, scoring nearest E2M1 reconstruction in FP64 with a column-order sum and breaking
ties toward the smallest word. An all-zero group stores only zero words.

The CPU encoder tabulates exact per-value errors for each matrix's distinct BF16
magnitudes; this changes neither the candidate search nor its summation order.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from tools.artifact.layouts import ExpertMatrixWords, ExpertRecordWords
from tools.artifact.numeric import E2M1_MAGNITUDES, decode_e4m3fn_word
from tools.convert.common.safetensors import ShardReader

from .inventory import EXPERTS, HIDDEN, INTERMEDIATE, LAYERS

_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
_MAGNITUDES = np.array(E2M1_MAGNITUDES)
MATRIX_DIVIDEND = 2688.0  # 448 (largest E4M3FN) x 6 (largest E2M1)
GROUP = 16
SCALE_WORDS = range(1, 127)
_SCALES = np.array([decode_e4m3fn_word(word) for word in SCALE_WORDS])
CHUNK_GROUPS = 512
MAX_THREADS = 8


def matrix_divisors(maxima: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 divisors `FP32(2688 / amax)` and multipliers `FP32(1 / divisor)`, both FP64 quotients.

    `maxima` holds the FP32 `amax` of each matrix; an all-zero matrix has divisor and multiplier 1.
    """

    maxima = maxima.double()
    divisors = torch.where(maxima == 0, 1.0, MATRIX_DIVIDEND / maxima).float()
    multipliers = (1.0 / divisors.double()).float()
    if not bool(
        (
            torch.isfinite(divisors)
            & (divisors > 0)
            & torch.isfinite(multipliers)
            & (multipliers > 0)
        ).all()
    ):
        raise ValueError("a matrix has no finite positive FP32 divisor")
    return divisors, multipliers


def _encode_matrix(words: np.ndarray, divisor: float, chunk_groups: int):
    """Encode one matrix from its raw BF16 words, with an exact per-magnitude error LUT."""

    shape = words.shape
    words = words.reshape(-1, GROUP)
    absolute = words & 0x7FFF
    present = np.zeros(0x7F80, dtype=np.bool_)
    present[absolute] = True
    magnitudes = np.flatnonzero(present).astype(np.uint32)
    compact = np.cumsum(present, dtype=np.intp) - 1
    groups = compact[absolute]
    target = (magnitudes << 16).view(np.float32).astype(np.float64) * divisor
    # Exact midpoint times scale in FP64. A midpoint below an even code is inclusive.
    thresholds = _SCALES[:, None] * _MIDPOINTS
    magnitude_codes = (target[:, None] > thresholds[:, 0]).astype(np.uint8)
    for i in range(1, len(_MIDPOINTS)):
        magnitude_codes += (
            target[:, None] >= thresholds[:, i] if i % 2 else target[:, None] > thresholds[:, i]
        )
    squared = np.square(target[:, None] - _MAGNITUDES[magnitude_codes] * _SCALES)
    codes = np.empty_like(words, dtype=np.uint8)
    scales = np.empty(len(groups), dtype=np.uint8)
    for begin in range(0, len(groups), chunk_groups):
        end = min(begin + chunk_groups, len(groups))
        group = groups[begin:end]
        score = squared[group[:, 0]]
        for column in range(1, GROUP):
            score += squared[group[:, column]]
        winner = score.argmin(axis=1)
        zero = (absolute[begin:end] == 0).all(axis=1)
        scales[begin:end] = np.where(zero, 0, winner + 1)
        signed = (
            magnitude_codes[group, winner[:, None]] | (words[begin:end] >> 15).astype(np.uint8) * 8
        )
        codes[begin:end] = np.where(zero[:, None], 0, signed)
    return codes.reshape(shape), scales.reshape(shape[0], -1)


def nvfp4_mse_bank(
    bank: torch.Tensor, chunk_groups: int = CHUNK_GROUPS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a CPU BF16 matrix bank [E,N,K] into natural-order codes, scales and multipliers."""

    if (
        bank.device.type != "cpu"
        or bank.dtype != torch.bfloat16
        or bank.ndim != 3
        or not all(bank.shape)
        or bank.shape[-1] % GROUP
        or chunk_groups <= 0
    ):
        raise ValueError(
            "expected a nonempty CPU BF16 [E,N,K] bank (K divisible by 16) and positive chunk size"
        )
    words = bank.contiguous().view(torch.int16).numpy().view(np.uint16)
    maxima = (words & 0x7FFF).max(axis=(1, 2))
    if (maxima >= 0x7F80).any():
        raise ValueError("the bank contains NaN or infinity")
    maxima = (maxima.astype(np.uint32) << 16).view(np.float32)
    divisors, multipliers = matrix_divisors(torch.from_numpy(maxima))
    codes = np.empty(words.shape, dtype=np.uint8)
    scales = np.empty((*words.shape[:2], words.shape[2] // GROUP), dtype=np.uint8)

    def encode(expert: int) -> None:
        codes[expert], scales[expert] = _encode_matrix(
            words[expert], divisors_list[expert], chunk_groups
        )

    divisors_list = divisors.tolist()
    threads = min(len(words), MAX_THREADS, torch.get_num_threads())
    if threads == 1:
        for expert in range(len(words)):
            encode(expert)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for _ in pool.map(encode, range(len(words))):
                pass
    return torch.from_numpy(codes), torch.from_numpy(scales), multipliers


GATE_UP = "mlp.experts.gate_up_proj"
DOWN = "mlp.experts.down_proj"


def expert_tensor_names(layer: int) -> tuple[str, str]:
    """Checkpoint names of a layer's fused gate|up `[256,1024,2048]` and down `[256,2048,512]`."""

    prefix = f"model.language_model.layers.{layer}."
    return prefix + GATE_UP, prefix + DOWN


@dataclass(frozen=True, slots=True)
class EncodedExperts:
    """One layer's routed experts encoded from the checkpoint.

    Gate is fused rows `[0,512)` and up rows `[512,1024)` of `gate_up_proj`; they share one
    multiplier because the fused matrix has one divisor.
    """

    gate_up_codes: torch.Tensor
    gate_up_scales: torch.Tensor
    gate_up_multipliers: torch.Tensor
    down_codes: torch.Tensor
    down_scales: torch.Tensor
    down_multipliers: torch.Tensor

    def words(self, expert: int) -> ExpertRecordWords:
        gate_up, gate_up_scales = self.gate_up_codes[expert], self.gate_up_scales[expert]
        return ExpertRecordWords(
            ExpertMatrixWords(gate_up[:INTERMEDIATE], gate_up_scales[:INTERMEDIATE]),
            ExpertMatrixWords(gate_up[INTERMEDIATE:], gate_up_scales[INTERMEDIATE:]),
            ExpertMatrixWords(self.down_codes[expert], self.down_scales[expert]),
        )

    def scale_words(self, expert: int) -> tuple[int, int, int]:
        """The FP32 words of the gate, up and down multipliers."""

        gate_up = int(self.gate_up_multipliers[expert : expert + 1].view(torch.int32)) & 0xFFFFFFFF
        down = int(self.down_multipliers[expert : expert + 1].view(torch.int32)) & 0xFFFFFFFF
        return gate_up, gate_up, down


def read_expert_bank(reader: ShardReader, name: str, shape: tuple[int, int, int]) -> torch.Tensor:
    tensor = reader.get(name)
    if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
        raise ValueError(f"{name}: expected BF16 {shape}, got {tensor.dtype} {tuple(tensor.shape)}")
    return tensor


class RtnExperts:
    """Routed experts encoded layer by layer from the checkpoint."""

    def __init__(self, reader: ShardReader) -> None:
        self.reader = reader

    def expert_layer(self, layer: int) -> EncodedExperts:
        gate_up_name, down_name = expert_tensor_names(layer)
        gate_up = read_expert_bank(self.reader, gate_up_name, (EXPERTS, 2 * INTERMEDIATE, HIDDEN))
        down = read_expert_bank(self.reader, down_name, (EXPERTS, HIDDEN, INTERMEDIATE))
        return EncodedExperts(*nvfp4_mse_bank(gate_up), *nvfp4_mse_bank(down))


def expert_checkpoint_names() -> list[str]:
    return [name for layer in range(LAYERS) for name in expert_tensor_names(layer)]


# ---------------------------------------------------------------------------- validation oracle


def _e4m3_positive_values() -> np.ndarray:
    """FP64 values of E4M3FN words 0..126 from their bit fields."""

    words = np.arange(127, dtype=np.int64)
    exponent, fraction = words >> 3, (words & 7).astype(np.float64)
    return np.where(
        exponent == 0, fraction * 2.0**-9, (1.0 + fraction / 8.0) * np.exp2(exponent - 7.0)
    )


_ORACLE_SCALES = _e4m3_positive_values()
# Candidate order for argmin: even codes first, so the first minimum of an exact tie is even.
_ORACLE_ORDER = np.array([0, 2, 4, 6, 1, 3, 5, 7])
_ORACLE_MAGNITUDES = np.array(E2M1_MAGNITUDES)[_ORACLE_ORDER]


def mse_oracle(rows: np.ndarray, divisors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy oracle of the group encoding of FP32 rows `[R,K]`, FP32 divisor per row.

    Each element picks its magnitude by argmin over all eight E2M1 magnitudes (even codes first),
    and the scale search compares FP64 errors summed in column order. Returns signed codes uint8
    `[R,K]` and scale words uint8 `[R,K/16]`.
    """

    per_row = rows.shape[1] // GROUP
    group_divisors = np.repeat(divisors.astype(np.float64), per_row)
    groups = rows.astype(np.float64).reshape(-1, GROUP) * group_divisors[:, None]
    target = np.abs(groups)
    best = np.full(len(groups), np.inf)
    best_codes = np.zeros(groups.shape, dtype=np.uint8)
    best_words = np.zeros(len(groups), dtype=np.uint8)
    for word in SCALE_WORDS:
        candidates = _ORACLE_MAGNITUDES * _ORACLE_SCALES[word]
        index = np.abs(target[..., None] - candidates).argmin(axis=-1)
        error = np.zeros(len(groups))
        for column in range(GROUP):
            delta = target[:, column] - candidates[index[:, column]]
            error = error + delta * delta
        better = error < best
        best[better] = error[better]
        best_codes[better] = _ORACLE_ORDER[index[better]]
        best_words[better] = word
    best_codes |= np.signbit(groups).astype(np.uint8) << 3
    zero = (target == 0).all(axis=1)
    best_codes[zero] = 0
    best_words[zero] = 0
    return best_codes.reshape(rows.shape), best_words.reshape(rows.shape[0], per_row)


def reference_divisor(amax: float) -> tuple[np.float32, int]:
    """Independent divisor and multiplier word for an FP32 matrix maximum (NumPy FP64 quotients)."""

    divisor = np.float32(1.0) if amax == 0 else np.float32(np.float64(MATRIX_DIVIDEND) / amax)
    multiplier = np.float32(np.float64(1.0) / np.float64(divisor))
    return divisor, int(np.array(multiplier, dtype=np.float32).view(np.uint32))
