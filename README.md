# arm64-metal-postcompile

Companion code and benchmarks for the blog post:
**[Yes, AI Can Write Raw ARM64 Machine Code — Here’s Why You Still Shouldn’t Skip the Compiler (Yet)](https://amund.blog/ai-raw-arm64-machine-code-dont-skip-compiler/)**

Benchmarked on an **Apple M2 Max MacBook Pro** (12 CPU cores, 30 GPU cores, 32 GB Unified Memory, 400 GB/s memory bandwidth, macOS 26.6.2, Swift 6.2.1, Metal 4).

## What’s Included

| Path | Description |
|---|---|
| `examples/raw_arm64_fib.py` | **40 bytes** of hand-encoded ARM64 machine code for `uint64_t fib(uint64_t n)` executed directly via macOS `MAP_JIT` + `ctypes` (zero compiler, zero assembler). |
| `src/RawMachineCode.swift` | **88 bytes** (22 hand-encoded 32-bit opcodes) of a 4-accumulator 128-bit ARM64 NEON SIMD dot product executed natively via `MAP_JIT`. |
| `asm/neon_kernels.s` | Hand-written ARM64 NEON `.s` assembly (`_neon_dot_f32`) linked into Swift via `@_silgen_name`. |
| `shaders/llm_kernels.metal` | Llama-7B SwiGLU MLP Transformer layer (`D=4096, M=11008`, 135.3M weights = 270.5 MB FP16 / 76.1 MB Q4_0, exceeding M2 Max’s 48 MB SLC):<br>• **Stage 0:** Naive scalar unfused FP16 baseline<br>• **Stage 1:** Coalesced `half4` + `simd_sum` + fused `Gate+Up+SwiGLU` & `Down+Residual`<br>• **Stage 2:** Fused 4-bit `Q4_0` (AoS 18B blocks) dequant-in-registers<br>• **Stage 3:** Split-scale 16-byte-aligned `Q4_0` (SoA `uint4` + `half` scales) |
| `src/main.swift` | Verified GPU (1-layer & 32-layer single-CB) + CPU benchmark suite with FP32 CPU reference oracle and `xcrun xctrace` profiling flags. |
| `tests/test_examples.py` | Automated `pytest` suite verifying numerical correctness, zero-warning builds, disassembly inspection, and speedups. |

## Summary Results (Apple M2 Max, AC Power)

### Experiment 1 — Metal GPU LLM Decoder Layer (`D=4096, M=11008`)

| Stage | 1-Layer GPU | 32L Single-CB Wall | Achieved BW (% of 400 GB/s) | 32L Wall tok/s | Cosine vs FP32 |
|---|---:|---:|---:|---:|---:|
| **Stage 0b: Baseline FP16 (1 CB)** | 7,830 µs | 256.8 ms *(32 syncs)* | 34.5 GB/s (8.6%) | 3.9 tok/s | `1.000000` |
| **Stage 1: Opt Fused FP16** | **770.6 µs** *(10.2×)* | **25.83 ms** *(0.32 ms sync)* | **351.1 GB/s (87.8%)** | **38.7 tok/s** | `1.000000` |
| **Stage 2: Opt Fused Q4_0 (AoS)** | **257.4 µs** *(30.4×)* | **8.35 ms** *(0.23 ms sync)* | **295.6 GB/s (73.9%)** | **119.8 tok/s** | `0.999722` |
| **Stage 3: Opt Fused Q4_0 (SoA)** | **248.0 µs** *(31.6×)* | **8.33 ms** *(0.24 ms sync)* | **306.9 GB/s (76.7%)** | **120.0 tok/s** | `0.999722` |

### Experiment 2 — CPU Dot Product (`Swift -O` vs. Disassembly-Guided Swift vs. NEON `.s` vs. 88B Raw Machine Code)

| Implementation | `N = 4,096` (L1) | Speedup | `N = 131,072` (L2/RAM) | Speedup |
|---|---:|---:|---:|---:|
| **1. Idiomatic Swift (`-O`, serial `fadd`)** | 3.877 µs (8.5 GB/s) | 1.00× | 119.271 µs (8.8 GB/s) | 1.00× |
| **2. Disasm-guided Swift (`4× SIMD4<Float>`)** | **0.289 µs (113.2 GB/s)** | **13.40×** | **12.071 µs (86.9 GB/s)** | **9.88×** |
| **3. Hand-written ARM64 NEON (`.s` assembly)** | 0.308 µs (106.6 GB/s) | 12.61× | 12.145 µs (86.3 GB/s) | 9.82× |
| **4. Raw ARM64 NEON machine code (88B `MAP_JIT`)** | 0.308 µs (106.4 GB/s) | 12.58× | 12.182 µs (86.1 GB/s) | 9.79× |

## Requirements & Usage

Requires an Apple Silicon Mac (`arm64` macOS) with Xcode Command Line Tools (`swiftc`, `clang`, `xcrun metal`, `xcrun metallib`).

```bash
# 1. Run the 40-byte raw ARM64 Fibonacci example (Python + MAP_JIT)
python3 examples/raw_arm64_fib.py

# 2. Build and run the full verified Metal GPU + CPU benchmark suite
make bench

# 3. Emit Swift ARM64 assembly and NEON disassembly for inspection
make inspect

# 4. Record Apple Instruments traces from the CLI (Time Profiler + Metal System Trace)
make trace

# 5. Run the automated verification suite
pytest -v
```

## License

MIT License — Amund Tveit.
