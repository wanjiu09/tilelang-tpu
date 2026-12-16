# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Source-only checks for RV loop-local tensor register reuse."""

import re

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm


OPTION = "tl.tpu_rv_loop_tr"


def _source(kernel, mode=None, model="rv"):
    config = {} if mode is None else {OPTION: mode}
    target = f"tpu -mcpu=bm1690e -tpu-programming-model={model}"
    with tvm.transform.PassContext(config=config):
        return tilelang.lower(kernel, target=target, runtime_mode="cmodel").kernel_source


def _loop(source):
    # Select the first serial loop.
    match = re.search(r"for \(int32_t .*?\) \{\n(.*?)^\s*\}", source, re.M | re.S)
    assert match, source
    return source[:match.start()], match[1], source[match.end():]


def _projection(sync=False):
    @T.prim_func
    def kernel(A: T.Tensor((8, 83), "float16"), B: T.Tensor((83, 16), "float16"),
               O: T.Tensor((8, 16), "float32")):
        with T.Kernel(1, is_cpu=True):
            a = T.alloc_shared((8, 16), "float16")
            b = T.alloc_shared((16, 16), "float16")
            acc = T.alloc_shared((8, 16), "float32")
            T.ppl_copy(A[0, 0], a)
            T.ppl_copy(B[0, 0], b)
            T.ppl_gemm(a, b, acc, accumulate=False)
            for part in T.serial(4):
                T.ppl_copy(A[0, (part + 1) * 16], a)
                T.ppl_copy(B[(part + 1) * 16, 0], b)
                if sync:
                    T.ppl_sync()
                T.ppl_gemm(a, b, acc, accumulate=True)
            a_tail = T.alloc_shared((8, 3), "float16")
            b_tail = T.alloc_shared((3, 16), "float16")
            T.ppl_copy(A[0, 80], a_tail)
            T.ppl_copy(B[80, 0], b_tail)
            T.ppl_gemm(a_tail, b_tail, acc, accumulate=True)
            T.ppl_copy(acc, O)

    return kernel


@pytest.mark.parametrize(("mode", "setups"), [(0, 5), (1, 3), (2, 0)])
def test_projection_reuses_local_views_but_refreshes_global_addresses(mode, setups):
    before, body, after = _loop(_source(_projection(), mode))
    assert before.count("rvt_fmm2_nn(") == 1
    assert body.count("rvt_tr(") == setups
    assert body.count("rvt_gr(") == 2
    assert body.count("rvt_dma_ld(") == 2
    assert body.count("rvt_fmm2a_nn(") == 1
    assert after.count("rvt_fmm2a_nn(") == 1
    # The K=3 tail must use fresh A and B views for DMA and for computation.
    tail = after.split("rvt_fmm2a_nn(")[0]
    assert tail.count("rvt_tr(") >= 4
    if mode == 1:
        # Only the shared slot is still overwritten by both loads and GEMM.
        assert re.findall(r"rvt_tr\((\d+),", body) == ["9"] * 3
        assert re.findall(r"rvt_dma_ld\((\d+),", body) == ["9", "9"]
        assert "rvt_fmm2a_nn(10, 8, 9," in body
        preheader = before.split("rvt_fmm2_nn(")[1]
        assert sorted(re.findall(r"rvt_tr\((\d+),", preheader)) == ["10", "8"]
    if mode == 2:
        # Check actual instruction operands, independent of the allocator's slot choices.
        views = dict(re.findall(r"rvt_tr\((\d+), (.*)", before))
        loads = re.findall(r"rvt_dma_ld\((\d+),", body)
        dst, a, b = re.search(r"rvt_fmm2a_nn\((\d+), (\d+), (\d+),", body).groups()
        assert len(set(loads + [dst, a, b])) == 5
        assert all("FREE_LAYOUT" in views[reg] for reg in loads)
        assert all("HW_ALIGN_LAYOUT" in views[reg] for reg in (dst, a, b))
        assert "DT_FP32" in views[dst]


def test_mhc_broadcast_is_distinct_from_the_scalar_dma_view():
    @T.prim_func
    def mix(X: T.Tensor((4, 32), "bfloat16"), W: T.Tensor((4, 1), "float32"),
            O: T.Tensor((1, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            raw = T.alloc_shared((1, 32), "bfloat16")
            activation = T.alloc_shared((1, 32), "float32")
            coefficient = T.alloc_shared((1, 1), "float32")
            product = T.alloc_shared((1, 32), "float32")
            total = T.alloc_shared((1, 32), "float32")
            T.ppl_fill(total, 0.0)
            # As in mHC, all five views are also used outside the source
            # loop. Otherwise TVM may sink their allocations into the loop.
            T.ppl_copy(X[0, 0], raw)
            T.ppl_copy(raw, activation)
            T.ppl_copy(W[0, 0], coefficient)
            T.ppl_mul(product, activation, coefficient)
            T.ppl_add(total, total, product)
            for i in T.serial(3):
                T.ppl_copy(X[i + 1, 0], raw)
                T.ppl_copy(raw, activation)
                T.ppl_copy(W[i + 1, 0], coefficient)
                T.ppl_mul(product, activation, coefficient)
                T.ppl_add(total, total, product)
            T.ppl_copy(total, O)

    before, body, _ = _loop(_source(mix, 2))
    assert body.count("rvt_gr(") == 2
    assert _loop(_source(mix, 0))[1].count("rvt_tr(") == 10
    assert "rvt_tr(" not in body
    assert body.count("rvt_fadd(") == 1
    views = dict(re.findall(r"rvt_tr\((\d+), (.*)", before + body.split("rvt_fmul(")[0]))
    weight = re.search(r"rvt_fmul\(\d+, \d+, (\d+)\)", body)[1]
    _, scalar = re.findall(r"rvt_dma_ld\((\d+),", body)
    assert scalar != weight
    assert "FREE_LAYOUT" in views[scalar] and ", 0}" not in views[scalar]
    assert "FREE_LAYOUT" in views[weight] and ", 0}" in views[weight]


def test_sync_prevents_reuse_across_iterations():
    kernel = _projection(sync=True)
    baseline = _source(kernel, 0)
    assert "rvt_sync_i(" in _loop(baseline)[1]
    assert _source(kernel, 2) == baseline


def test_dynamic_local_column_address_stays_in_loop():
    @T.prim_func
    def copy_columns(A: T.Tensor((8, 64), "float16"), O: T.Tensor((8, 64), "float16")):
        with T.Kernel(1, is_cpu=True):
            part = T.alloc_shared((8, 16), "float16")
            tile = T.alloc_shared((8, 64), "float16")
            T.ppl_copy(A[0, 0], part)
            T.ppl_copy(part, tile[0, 0])
            for i in T.serial(4):
                T.ppl_copy(A[0, i * 16], part)
                T.ppl_copy(part, tile[0, i * 16])
            T.ppl_copy(tile, O)

    baseline = _source(copy_columns, 0)
    assert "rvt_dma_cp(" in _loop(baseline)[1]
    assert _source(copy_columns, 2) == baseline


def test_register_pressure_falls_back_without_partial_hoisting():
    # Five local buffers each need DMA and aligned arithmetic views.
    @T.prim_func
    def sum_rows(A: T.Tensor((20, 32), "float32"), O: T.Tensor((4, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            a = T.alloc_shared((1, 32), "float32")
            b = T.alloc_shared((1, 32), "float32")
            c = T.alloc_shared((1, 32), "float32")
            d = T.alloc_shared((1, 32), "float32")
            e = T.alloc_shared((1, 32), "float32")
            T.ppl_fill(a, 0.0)
            T.ppl_fill(b, 0.0)
            T.ppl_fill(c, 0.0)
            T.ppl_fill(d, 0.0)
            T.ppl_fill(e, 0.0)
            for i in T.serial(4):
                T.ppl_copy(A[i, 0], a)
                T.ppl_copy(A[i + 4, 0], b)
                T.ppl_copy(A[i + 8, 0], c)
                T.ppl_copy(A[i + 12, 0], d)
                T.ppl_copy(A[i + 16, 0], e)
                T.ppl_add(a, a, b)
                T.ppl_add(a, a, c)
                T.ppl_add(a, a, d)
                T.ppl_add(a, a, e)
                T.ppl_copy(a, O[i, 0])

    assert _source(sum_rows, 2) == _source(sum_rows, 0)


def test_disabled_by_default_and_inactive_on_tpukernel():
    kernel = _projection()
    assert _source(kernel) == _source(kernel, 0)
    assert _source(kernel, 2, "tpukernel") == _source(kernel, 0, "tpukernel")
