# arm64-metal-postcompile

Companion code and benchmarks for the blog post:
**[Yes, AI Can Write Raw ARM64 Machine Code — Here’s Why You Still Shouldn’t Skip the Compiler (Yet)](https://amund.blog/ai-raw-arm64-machine-code-dont-skip-compiler/)**

Benchmarked on an **Apple M2 Max MacBook Pro** (12 CPU cores, 30 GPU cores, 32 GB Unified Memory, 400 GB/s memory bandwidth, macOS 26.6.2, Swift 6.2.1, Metal 4).

## What’s Included

| Path | Description |
|---|---|
| `examples/raw_arm64_fib.py` | **40 bytes** of hand-encoded ARM64 machine code for `uint64_t fib(uint64_t n)` executed directly via macOS `MAP_JIT` + `ctypes` (zero compiler, zero assembler). |
| `src/RawMachineCode.swift` | **88 bytes** (4-accumulator) and **160 bytes** (Stage 4 Carbon 8-accumulator, base+offset `ldp`) of hand-encoded 128-bit ARM64 NEON SIMD machine code executed natively via `MAP_JIT`. |
| `asm/neon_kernels.s` | Hand-written 4-accumulator and 8-accumulator ARM64 NEON `.s` assembly linked into Swift via `@_silgen_name`. |
| `shaders/llm_kernels.metal` | Llama-7B SwiGLU MLP Transformer layer (`D=4096, M=11008`, 135.3M weights = 270.5 MB FP16 / 76.1 MB Q4_0, exceeding M2 Max’s 48 MB SLC):<br>• **Stage 0:** Naive scalar unfused FP16 baseline<br>• **Stage 1:** Coalesced `half4` + `simd_sum` + fused `Gate+Up+SwiGLU` & `Down+Residual`<br>• **Stage 2:** Fused 4-bit `Q4_0` (AoS 18B blocks) dequant-in-registers<br>• **Stage 3:** Split-scale 16-byte-aligned `Q4_0` (SoA `uint4` + `half` scales)<br>• **Stage 4 (Carbon 2nd Opinion):** Marlin-style IEEE-754 binary16 mantissa bit-unpack (`0x64006400` / `0x54005400`) eliminating `int -> float` conversions and 24/28 bit-shifts per block |
| `src/main.swift` | Verified GPU (1-layer & 32-layer single-CB) + CPU benchmark suite with FP32 CPU reference oracle and `xcrun xctrace` profiling flags. |
| `tests/test_examples.py` | Automated `pytest` suite verifying numerical correctness, zero-warning builds, disassembly inspection, and speedups. |

## Summary Results (Apple M2 Max, AC Power)

### Experiment 1 — Metal GPU LLM Decoder Layer (`D=4096, M=11008`)

| Stage | 1-Layer GPU | 32L Single-CB Wall | Achieved BW (% of 400 GB/s) | 32L Wall tok/s | Cosine vs FP32 |
|---|---:|---:|---:|---:|---:|
| **Stage 0b: Baseline FP16 (1 CB)** | 7,798 µs | 255.6 ms *(32 syncs)* | 34.7 GB/s (8.7%) | 3.9 tok/s | `1.000000` |
| **Stage 1: Opt Fused FP16** | **756.5 µs** *(10.3×)* | **24.97 ms** *(0.26 ms sync)* | **357.6 GB/s (89.4%)** | **40.0 tok/s** | `1.000000` |
| **Stage 2: Opt Fused Q4_0 (AoS)** | **251.0 µs** *(31.1×)* | **8.09 ms** *(0.22 ms sync)* | **303.1 GB/s (75.8%)** | **123.6 tok/s** | `0.999722` |
| **Stage 3: Opt Fused Q4_0 (SoA)** | **246.0 µs** *(31.7×)* | **8.12 ms** *(0.24 ms sync)* | **309.3 GB/s (77.3%)** | **123.2 tok/s** | `0.999722` |
| **Stage 4: Carbon IEEE-754 Bit-Unpack Q4_0** | **232.7 µs** *(33.5×)* | **7.81 ms** *(0.21 ms sync)* | **327.0 GB/s (81.8%)** | **128.1 tok/s** | `0.999722` |

### Experiment 2 — CPU Dot Product (`Swift -O` vs. Disassembly-Guided Swift vs. NEON `.s` vs. Raw Machine Code)

| Implementation | `N = 4,096` (L1) | Speedup | `N = 131,072` (L2/RAM) | Speedup |
|---|---:|---:|---:|---:|
| **1. Idiomatic Swift (`-O`, serial `fadd`)** | 3.940 µs (8.3 GB/s) | 1.00× | 117.220 µs (8.9 GB/s) | 1.00× |
| **2. Disasm-guided Swift (`4× SIMD4<Float>`)** | 0.282 µs (116.1 GB/s) | 13.96× | 11.834 µs (88.6 GB/s) | 9.91× |
| **3. Hand-written ARM64 NEON (`4× .s` ASM)** | 0.307 µs (106.7 GB/s) | 12.83× | 12.009 µs (87.3 GB/s) | 9.76× |
| **4. Raw ARM64 NEON machine code (`88B MAP_JIT`)** | 0.301 µs (109.0 GB/s) | 13.10× | 11.996 µs (87.4 GB/s) | 9.77× |
| **5. Carbon Swift (`8× SIMD4<Float>`)** | **0.219 µs (149.4 GB/s)** | **17.96×** | **11.867 µs (88.4 GB/s)** | **9.88×** |
| **6. Carbon ARM64 NEON (`8× .s` ASM)** | **0.219 µs (149.9 GB/s)** | **18.03×** | 11.920 µs (88.0 GB/s) | 9.83× |
| **7. Carbon Raw ARM64 NEON (`160B MAP_JIT`)** | **0.222 µs (147.7 GB/s)** | **17.76×** | 12.079 µs (86.8 GB/s) | 9.70× |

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
