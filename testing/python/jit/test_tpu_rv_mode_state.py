# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""RV mode-state source regressions and single-kernel CModel numerical cases."""

import argparse

import pytest
import torch

import tilelang
import tilelang.language as T
from tilelang import tvm

from test_tpu_rv_dq2 import make_kernel as make_dq2


TARGET = "tpu -mcpu=bm1690e -tpu-programming-model=rv"
OPTION = "tl.tpu_rv_mode_state"
SHAPE = (4, 33)


@T.prim_func
def convert_mul_add(A: T.Tensor(SHAPE, "float32"), O: T.Tensor(SHAPE, "float32")):
    with T.Kernel(1, is_cpu=True):
        x = T.alloc_shared(SHAPE, "float32")
        h = T.alloc_shared(SHAPE, "float16")
        y = T.alloc_shared(SHAPE, "float16")
        T.ppl_copy(A, x)
        T.ppl_copy(x, h)
        T.ppl_mul(y, h, h)
        T.ppl_add(y, y, h)
        T.ppl_copy(y, x)
        T.ppl_copy(x, O)


@T.prim_func
def conditional_loop(A: T.Tensor(SHAPE, "float32"), O: T.Tensor(SHAPE, "float32")):
    with T.Kernel(1, is_cpu=True):
        x = T.alloc_shared(SHAPE, "float32")
        y = T.alloc_shared(SHAPE, "float32")
        T.ppl_copy(A, x)
        T.ppl_copy(A, y)
        for i in T.serial(3):
            for j in T.serial(i):
                if j == 0:
                    T.ppl_add(y, y, x)
                else:
                    T.ppl_subtract(y, y, x)
            # The inner loop does not execute on the first outer iteration.
            T.ppl_mul(y, y, x)
        T.ppl_copy(y, O)


def source_of(kernel, mask):
    with tvm.transform.PassContext(config={OPTION: mask}):
        return tilelang.lower(kernel, target=TARGET, runtime_mode="cmodel").kernel_source


@pytest.mark.parametrize("mask", range(4))
def test_independent_round_and_saturation_elimination(mask):
    source = source_of(convert_mul_add, mask)
    assert source.count("rvt_cfg_round_mode(0);") == (1 if mask & 1 else 4)
    saturation = [line.strip() for line in source.splitlines() if "rvt_cfg_satu(" in line]
    enabled = "rvt_cfg_satu(0, true);"
    disabled = "rvt_cfg_satu(0, false);"
    assert saturation == ([enabled, disabled, enabled] if mask & 2 else
                          [enabled, disabled, disabled, enabled])

    # All descriptors, conversion, arithmetic and synchronization calls retain
    # exactly their baseline order, arguments and multiplicity.
    def other_rv_calls(text):
        return [line.strip() for line in text.splitlines() if line.lstrip().startswith("rvt_")
                and not line.lstrip().startswith(("rvt_cfg_satu(", "rvt_cfg_round_mode("))]

    assert other_rv_calls(source) == other_rv_calls(source_of(convert_mul_add, 0))


def test_branch_arms_and_possibly_empty_loop():
    source = source_of(conditional_loop, 3)
    # TIR simplification may express the arms as two complementary ifs.
    for consumer in ("rvt_fadd(", "rvt_fsub(", "rvt_fmul("):
        before_consumer, source = source.split(consumer, 1)
        if consumer != "rvt_fmul(":
            before_consumer = before_consumer.rsplit("{\n", 1)[1]
        assert "rvt_cfg_round_mode(0);" in before_consumer
        assert "rvt_cfg_satu(0, false);" in before_consumer


def test_fill_preserves_modes_and_gemm_ends_reuse():
    @T.prim_func
    def matmul(A: T.Tensor((16, 16), "float16"), O: T.Tensor((16, 16), "float32")):
        with T.Kernel(1, is_cpu=True):
            a = T.alloc_shared((16, 16), "float16")
            b = T.alloc_shared((16, 16), "float16")
            acc = T.alloc_shared((16, 16), "float32")
            T.ppl_copy(A, a)
            T.ppl_add(b, a, a)
            T.ppl_fill(acc, 0.0)
            T.ppl_gemm(a, b, acc, accumulate=True)
            T.ppl_add(acc, acc, acc)
            T.ppl_copy(acc, O)

    source = source_of(matmul, 3)
    between = source.split("rvt_fadd(", 1)[1]
    before_gemm, after_gemm = between.split("rvt_fmm2a_nn(", 1)
    assert "rvt_cr(" in before_gemm and "rvt_cfg_quant(" in before_gemm
    assert "rvt_cfg_satu(" not in before_gemm
    before_add = after_gemm.split("rvt_fadd(", 1)[0]
    assert "rvt_cfg_satu(0, false);" in before_add
    assert "rvt_cfg_round_mode(0);" in before_add


def test_sync_requires_fresh_configuration():
    @T.prim_func
    def sync_between_ops(A: T.Tensor(SHAPE, "float32"), O: T.Tensor(SHAPE, "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared(SHAPE, "float32")
            y = T.alloc_shared(SHAPE, "float32")
            T.ppl_copy(A, x)
            T.ppl_rsqrt(y, x)
            T.ppl_add(y, y, x)
            T.ppl_copy(y, O)

    source = source_of(sync_between_ops, 3)
    region = source.split("rvt_sfu_rsqrt(", 1)[1].split("rvt_fadd(", 1)[0]
    after_sync = region.split("rvt_sync_i(", 1)[1]
    assert "rvt_cfg_round_mode(0);" in after_sync
    assert "rvt_cfg_satu(0, false);" in after_sync


def test_dq2_switches_to_truncation_and_back():
    source = source_of(make_dq2(), 3)
    segments = source.split("rvt_lshr(")
    assert len(segments) == 3  # The kernel runs DQ2 twice.
    for before, after in zip(segments, segments[1:]):
        assert before.rsplit("rvt_cfg_round_mode(", 1)[1].startswith("2);")
        before_conversion = after.split("rvt_cvt_i2f(", 1)[0]
        assert "rvt_cfg_round_mode(0);" in before_conversion


def test_explicit_raw_mode_writes_are_preserved():
    @T.prim_func
    def raw_modes(A: T.Tensor((1,), "float32")):
        T.rvt_kernel_start()
        T.rvt_cfg_round_mode(0)
        T.rvt_cfg_round_mode(0)
        T.rvt_cfg_satu(False, False)
        T.rvt_cfg_satu(False, False)
        T.rvt_sync_all()

    optimized = source_of(raw_modes, 3)
    assert optimized.count("rvt_cfg_round_mode(") == 2
    assert optimized.count("rvt_cfg_satu(") == 2
    assert optimized == source_of(raw_modes, 0)


def run_numeric(case, mask):
    kernel = convert_mul_add if case == "convert-mul-add" else conditional_loop
    tilelang.disable_cache()
    compiled = tilelang.compile(kernel, out_idx=[1], target=TARGET, runtime_mode="cmodel",
                                pass_configs={OPTION: mask})
    if case == "convert-mul-add":
        # FP32 values exactly halfway between FP16 neighbours exercise both
        # parities and signs of round-to-nearest-even.
        samples = torch.tensor([1 + 2**-11, 1 + 3 * 2**-11, -1 - 2**-11, -1 - 3 * 2**-11])
        x = samples.repeat(SHAPE[1]).reshape(SHAPE)
        half = x.half()
        expected = (half * half + half).float()
    else:
        x = (torch.arange(SHAPE[0] * SHAPE[1]).reshape(SHAPE) % 11 - 5).float() / 4
        expected = x.clone()
        for i in range(3):
            for j in range(i):
                expected = expected + x if j == 0 else expected - x
            expected = expected * x
    actual = compiled(x)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    print(f"{case} mask={mask} matched the reference byte for byte")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("convert-mul-add", "conditional-loop"), required=True)
    parser.add_argument("--mask", type=int, choices=range(4), default=3)
    args = parser.parse_args()
    run_numeric(args.case, args.mask)
