"""Compress (quantise) a GGUF model with llama.cpp's own quantiser, via llama-cpp-python.

    <python with llama-cpp-python> tools/quantize_gguf.py IN.gguf OUT.gguf Q4_K_M

Quantising stores each weight in fewer bits: f16 uses 16, Q8_0 about 8.5,
Q5_K_M about 5.7, Q4_K_M about 4.9. Fewer bits = smaller, faster, and slightly
less exact. Which level a task can afford is measured, not assumed:
tools/baseline.py on the held-out days for each file.
"""
from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import load_cuda  # noqa: E402

TYPES = {"Q8_0": "LLAMA_FTYPE_MOSTLY_Q8_0", "Q6_K": "LLAMA_FTYPE_MOSTLY_Q6_K",
         "Q5_K_M": "LLAMA_FTYPE_MOSTLY_Q5_K_M", "Q4_K_M": "LLAMA_FTYPE_MOSTLY_Q4_K_M"}


def main(argv=None) -> int:
    src, dst, kind = (argv or sys.argv[1:])[:3]
    load_cuda()
    import llama_cpp
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = getattr(llama_cpp, TYPES[kind])
    t0 = time.time()
    rc = llama_cpp.llama_model_quantize(src.encode(), dst.encode(), ctypes.byref(params))
    if rc != 0:
        print(f"quantize failed with code {rc}")
        return 1
    print(f"{kind}: {Path(dst).stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f}s -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
