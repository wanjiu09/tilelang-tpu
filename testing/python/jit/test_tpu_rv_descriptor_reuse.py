# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Source regression tests and a single-kernel BM1690E RV CModel worker."""

import argparse
import json
from pathlib import Path
import re

import pytest
import torch

import tilelang
import tilelang.language as T


TARGET = "tpu -mcpu=bm1690e -tpu-programming-model=rv"
CASES = ("dual_projection", "fill_accumulate", "rebind")
DTYPES = ("float16", "bfloat16")


def dual_projection_kernel(dtype):
    @T.prim_func
    def dual_projection(X: T.Tensor((16, 64), dtype), Gate: T.Tensor((16, 64), dtype),
                        Up: T.Tensor((16, 64), dtype), G: T.Tensor((16, 16), "float32"),
                        U: T.Tensor((16, 16), "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((16, 64), dtype)
            gate = T.alloc_shared((16, 64), dtype)
            up = T.alloc_shared((16, 64), dtype)
            g = T.alloc_shared((16, 16), "float32")
            u = T.alloc_shared((16, 16), "float32")
            T.ppl_copy(X, x)
            T.ppl_copy(Gate, gate)
            T.ppl_copy(Up, up)
            T.ppl_fill(g, T.float32(0))
            T.ppl_gemm(x, gate, g, transpose_B=True, accumulate=False)
            T.ppl_fill(u, T.float32(0))
            T.ppl_gemm(x, up, u, transpose_B=True, accumulate=False)
            T.ppl_copy(g, G)
            T.ppl_copy(u, U)

    return dual_projection


def accumulation_kernel(rebind, dtype):
    @T.prim_func
    def accumulate(X: T.Tensor((16, 64), dtype), W: T.Tensor((16, 64), dtype),
                   C: T.Tensor((16, 16), "float32"), D: T.Tensor((16, 16), "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((16, 64), dtype)
            w = T.alloc_shared((16, 64), dtype)
            c = T.alloc_shared((16, 16), "float32")
            d = T.alloc_shared((16, 16), "float32")
            T.ppl_copy(X, x)
            T.ppl_copy(W, w)
            if rebind:
                T.ppl_fill(c, T.float32(3))
                T.ppl_fill(d, T.float32(7))
            else:
                T.ppl_fill(d, T.float32(7))
                T.ppl_fill(c, T.float32(3))
            T.ppl_gemm(x, w, c, transpose_B=True, accumulate=True)
            T.ppl_copy(c, C)
            T.ppl_copy(d, D)

    return accumulate


def make_kernel(case, dtype):
    if case == "dual_projection":
        return dual_projection_kernel(dtype)
    return accumulation_kernel(case == "rebind", dtype)


def compute_trace(source):
    # DMA copies use FREE_LAYOUT. Only aligned TR bindings and compute operations
    # belong to the fill/GEMM sequence checked here.
    pattern = (r"rvt_tr\((\d+),[^;\n]*\bHW_ALIGN_LAYOUT\b|"
               r"(rvt_cp|rvt_fmm2_nt|rvt_fmm2a_nt)\(")
    return [f"TR{slot}" if slot else command for slot, command in re.findall(pattern, source)]


def check_source(source, case, baseline=False):
    events = compute_trace(source)
    fill = ["TR10", "rvt_cp"]
    configure_output = ["TR10"] if baseline else []
    if case == "dual_projection":
        first_gemm = ["TR8", "TR9"] + configure_output + ["rvt_fmm2_nt"]
        shared_input = ["TR8"] if baseline else []
        second_gemm = shared_input + ["TR9"] + configure_output + ["rvt_fmm2_nt"]
        expected = fill + first_gemm + fill + second_gemm
    else:
        if case == "rebind":
            configure_output = ["TR10"]
        expected = fill + fill + ["TR8", "TR9"] + configure_output + ["rvt_fmm2a_nt"]
    assert events == expected, f"{case}: expected {expected}, got {events}"
    return events


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rv_descriptor_reuse_source(case, dtype):
    source = tilelang.lower(make_kernel(case, dtype), target=TARGET, runtime_mode="cmodel").kernel_source
    check_source(source, case)


def test_branch_join_and_loop_entry_rebind():
    @T.prim_func
    def kernel(X: T.Tensor((16, 64), "float16"), W: T.Tensor((16, 64), "float16"),
               C: T.Tensor((16, 16), "float32"), D: T.Tensor((16, 16), "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((16, 64), "float16")
            w = T.alloc_shared((16, 64), "float16")
            c = T.alloc_shared((16, 16), "float32")
            d = T.alloc_shared((16, 16), "float32")
            T.ppl_copy(X, x)
            T.ppl_copy(W, w)
            T.ppl_fill(d, T.float32(-1))
            for i in T.serial(3):
                # Later iterations enter with TR10 bound to c by the GEMM.
                T.ppl_fill(d, T.float32(7))
                if i % 2 == 0:
                    T.ppl_fill(c, T.float32(3))
                # The fallthrough path still has TR10 bound to d.
                T.ppl_gemm(x, w, c, transpose_B=True, accumulate=False)
            T.ppl_copy(c, C)
            T.ppl_copy(d, D)

    source = tilelang.lower(kernel, target=TARGET, runtime_mode="cmodel").kernel_source
    assert re.search(r"\bfor\s*\(", source) and re.search(r"\bif\s*\(", source)
    assert compute_trace(source) == ["TR10", "rvt_cp"] * 3 + ["TR8", "TR9", "TR10", "rvt_fmm2_nt"]


def run_cmodel(compiled, case, dtype):
    # Small integral inputs keep the FP32 reference exact, even across different
    # accumulation orders. Independent weights expose incorrect source reuse.
    torch_dtype = getattr(torch, dtype)
    rng = torch.Generator().manual_seed(1690)
    x = torch.randint(-3, 4, (16, 64), generator=rng).to(torch_dtype)
    w = torch.randint(-3, 4, (16, 64), generator=rng).to(torch_dtype)
    result = torch.full((16, 16), float("nan"), dtype=torch.float32)
    other = torch.full_like(result, float("nan"))
    expected = x.float() @ w.float().T
    if case == "dual_projection":
        up = torch.randint(-3, 4, (16, 64), generator=rng).to(torch_dtype)
        compiled(x, w, up, result, other)
        other_expected = x.float() @ up.float().T
    else:
        compiled(x, w, result, other)
        expected += 3
        other_expected = torch.full_like(other, 7)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(other, other_expected, rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="Expect pre-optimization RV source")
    parser.add_argument("--save-source", type=Path, help="Write generated kernel C to this file")
    args = parser.parse_args()
    tilelang.disable_cache()
    kernel = make_kernel(args.case, args.dtype)
    if args.source_only:
        source = tilelang.lower(kernel, target=TARGET, runtime_mode="cmodel").kernel_source
    else:
        output_indices = [3, 4] if args.case == "dual_projection" else [2, 3]
        compiled = tilelang.compile(kernel, out_idx=output_indices, target=TARGET, runtime_mode="cmodel")
        source = compiled.artifact.kernel_source
    if args.save_source:
        args.save_source.write_text(source, encoding="utf-8")
    trace = check_source(source, args.case, args.baseline)
    if not args.source_only:
        run_cmodel(compiled, args.case, args.dtype)
    print(json.dumps({"case": args.case, "dtype": args.dtype, "trace": trace, "source_passed": True,
                      "numerical_passed": None if args.source_only else True}), flush=True)
