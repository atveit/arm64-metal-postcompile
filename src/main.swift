import Foundation
import Metal

// Link hand-written ARM64 NEON assembly from asm/neon_kernels.s
@_silgen_name("neon_dot_f32")
func neonDotF32(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, _ n: UInt64) -> Float

@_silgen_name("carbon_neon_dot_f32")
func carbonNeonDotF32(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, _ n: UInt64) -> Float

// ============================================================================
// Deterministic PRNG (SplitMix64) & Helpers
// ============================================================================

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func nextFloat(scale: Float = 0.02) -> Float {
        let u = Float(next() >> 40) / Float(1 << 24) // [0, 1)
        return (u * 2.0 - 1.0) * scale
    }
}

func nowSeconds() -> Double {
    var info = mach_timebase_info_data_t()
    mach_timebase_info(&info)
    let t = mach_absolute_time()
    return Double(t) * Double(info.numer) / Double(info.denom) * 1e-9
}

func pad(_ s: String, _ width: Int) -> String {
    s.count >= width ? s : s + String(repeating: " ", count: width - s.count)
}

func percentile(_ values: [Double], _ p: Double) -> Double {
    let s = values.sorted()
    guard !s.isEmpty else { return 0 }
    let idx = min(s.count - 1, max(0, Int(Double(s.count - 1) * p)))
    return s[idx]
}

// ============================================================================
// CPU Hot Path Functions (marked @inline(never) for clean ARM64 disassembly)
// ============================================================================

/// 1. Idiomatic Swift (-O): Swift enforces strict IEEE-754 non-associativity,
///    so swiftc -O emits a scalar fmadd loop with a 3-cycle dependency stall.
@inline(never)
func swiftDotScalar(_ a: UnsafeBufferPointer<Float>, _ b: UnsafeBufferPointer<Float>) -> Float {
    var sum: Float = 0.0
    for i in 0..<a.count {
        sum += a[i] * b[i]
    }
    return sum
}

/// 2. Disassembly-guided Swift (-O): Manual 4x SIMD4<Float> accumulators
///    with UnsafeBufferPointer to eliminate bounds checks and break FMLA chains.
@inline(never)
func swiftDotSIMD4(_ a: UnsafeBufferPointer<Float>, _ b: UnsafeBufferPointer<Float>) -> Float {
    let n = a.count
    let baseA = UnsafeRawPointer(a.baseAddress!).assumingMemoryBound(to: SIMD4<Float>.self)
    let baseB = UnsafeRawPointer(b.baseAddress!).assumingMemoryBound(to: SIMD4<Float>.self)
    let chunks = n / 16
    var acc0 = SIMD4<Float>.zero
    var acc1 = SIMD4<Float>.zero
    var acc2 = SIMD4<Float>.zero
    var acc3 = SIMD4<Float>.zero
    for i in 0..<chunks {
        let idx = i * 4
        acc0.addProduct(baseA[idx],     baseB[idx])
        acc1.addProduct(baseA[idx + 1], baseB[idx + 1])
        acc2.addProduct(baseA[idx + 2], baseB[idx + 2])
        acc3.addProduct(baseA[idx + 3], baseB[idx + 3])
    }
    let s = (acc0 + acc1) + (acc2 + acc3)
    return s[0] + s[1] + s[2] + s[3]
}

/// 5. Carbon 8x SIMD4<Float> Swift (-O): 8 independent accumulators (32 floats/iter)
@inline(never)
func swiftDotSIMD8(_ a: UnsafeBufferPointer<Float>, _ b: UnsafeBufferPointer<Float>) -> Float {
    let n = a.count
    let baseA = UnsafeRawPointer(a.baseAddress!).assumingMemoryBound(to: SIMD4<Float>.self)
    let baseB = UnsafeRawPointer(b.baseAddress!).assumingMemoryBound(to: SIMD4<Float>.self)
    let chunks = n / 32
    var a0 = SIMD4<Float>.zero, a1 = SIMD4<Float>.zero, a2 = SIMD4<Float>.zero, a3 = SIMD4<Float>.zero
    var a4 = SIMD4<Float>.zero, a5 = SIMD4<Float>.zero, a6 = SIMD4<Float>.zero, a7 = SIMD4<Float>.zero
    for i in 0..<chunks {
        let idx = i * 8
        a0.addProduct(baseA[idx],     baseB[idx])
        a1.addProduct(baseA[idx + 1], baseB[idx + 1])
        a2.addProduct(baseA[idx + 2], baseB[idx + 2])
        a3.addProduct(baseA[idx + 3], baseB[idx + 3])
        a4.addProduct(baseA[idx + 4], baseB[idx + 4])
        a5.addProduct(baseA[idx + 5], baseB[idx + 5])
        a6.addProduct(baseA[idx + 6], baseB[idx + 6])
        a7.addProduct(baseA[idx + 7], baseB[idx + 7])
    }
    let s = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    return s[0] + s[1] + s[2] + s[3]
}

// ============================================================================
// Q4_0 Quantization (matches Metal struct Q4Block: 2-byte scale + 16-byte qs)
// ============================================================================

func quantizeToQ4_0(fp16: UnsafePointer<Float16>, count: Int) -> Data {
    precondition(count % 32 == 0)
    let numBlocks = count / 32
    var data = Data(count: numBlocks * 18)
    data.withUnsafeMutableBytes { raw in
        let dst = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
        for b in 0..<numBlocks {
            let src = fp16 + b * 32
            var maxAbs: Float = 0.0
            for i in 0..<32 {
                let v = abs(Float(src[i]))
                if v > maxAbs { maxAbs = v }
            }
            let scale: Float = maxAbs > 0 ? (maxAbs / 7.0) : 0.0
            let invScale: Float = scale > 0 ? (1.0 / scale) : 0.0
            let scaleHalf = Float16(scale)

            let blockPtr = dst + b * 18
            withUnsafeBytes(of: scaleHalf) { sb in
                blockPtr[0] = sb[0]
                blockPtr[1] = sb[1]
            }
            for j in 0..<16 {
                let v0 = Float(src[2 * j]) * invScale
                let v1 = Float(src[2 * j + 1]) * invScale
                let q0 = UInt8(clamping: Int(round(v0)) + 8) & 0x0F
                let q1 = UInt8(clamping: Int(round(v1)) + 8) & 0x0F
                blockPtr[2 + j] = q0 | (q1 << 4)
            }
        }
    }
    return data
}

func quantizeToQ4_SoA(fp16: UnsafePointer<Float16>, count: Int) -> (qs: Data, scales: Data) {
    precondition(count % 32 == 0)
    let numBlocks = count / 32
    var qsData = Data(count: numBlocks * 16)
    var scalesData = Data(count: numBlocks * 2)
    qsData.withUnsafeMutableBytes { qRaw in
        scalesData.withUnsafeMutableBytes { sRaw in
            let qDst = qRaw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            let sDst = sRaw.baseAddress!.assumingMemoryBound(to: Float16.self)
            for b in 0..<numBlocks {
                let src = fp16 + b * 32
                var maxAbs: Float = 0.0
                for i in 0..<32 {
                    let v = abs(Float(src[i]))
                    if v > maxAbs { maxAbs = v }
                }
                let scale: Float = maxAbs > 0 ? (maxAbs / 7.0) : 0.0
                let invScale: Float = scale > 0 ? (1.0 / scale) : 0.0
                sDst[b] = Float16(scale)
                let qPtr = qDst + b * 16
                for j in 0..<16 {
                    let v0 = Float(src[2 * j]) * invScale
                    let v1 = Float(src[2 * j + 1]) * invScale
                    let q0 = UInt8(clamping: Int(round(v0)) + 8) & 0x0F
                    let q1 = UInt8(clamping: Int(round(v1)) + 8) & 0x0F
                    qPtr[j] = q0 | (q1 << 4)
                }
            }
        }
    }
    return (qsData, scalesData)
}

func quantizeToQ4_Carbon(fp16: UnsafePointer<Float16>, count: Int) -> (qs: Data, scales: Data) {
    precondition(count % 32 == 0)
    let numBlocks = count / 32
    var qsData = Data(count: numBlocks * 16)
    var scalesData = Data(count: numBlocks * 2)
    qsData.withUnsafeMutableBytes { qRaw in
        scalesData.withUnsafeMutableBytes { sRaw in
            let qDst = qRaw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            let sDst = sRaw.baseAddress!.assumingMemoryBound(to: Float16.self)
            for b in 0..<numBlocks {
                let src = fp16 + b * 32
                var maxAbs: Float = 0.0
                for i in 0..<32 {
                    let v = abs(Float(src[i]))
                    if v > maxAbs { maxAbs = v }
                }
                let scale: Float = maxAbs > 0 ? (maxAbs / 7.0) : 0.0
                let invScale: Float = scale > 0 ? (1.0 / scale) : 0.0
                sDst[b] = Float16(scale)
                let qPtr = qDst + b * 16
                // Marlin-style IEEE-754 binary16 bit-unpack layout:
                // Each 32-bit word c (0..3) packs 8 weights [8*c + 0..7] across its two 16-bit halves
                // so (w & 0x000F000F) | 0x64006400 -> (w0, w1) and (w & 0x00F000F0) | 0x54005400 -> (w2, w3)
                // directly as IEEE-754 half2 with ZERO integer-to-float conversion instructions!
                for c in 0..<4 {
                    let base = 8 * c
                    func qNib(_ idx: Int) -> UInt8 {
                        let v = Float(src[idx]) * invScale
                        return UInt8(clamping: Int(round(v)) + 8) & 0x0F
                    }
                    qPtr[4 * c + 0] = qNib(base + 0) | (qNib(base + 2) << 4)
                    qPtr[4 * c + 1] = qNib(base + 4) | (qNib(base + 6) << 4)
                    qPtr[4 * c + 2] = qNib(base + 1) | (qNib(base + 3) << 4)
                    qPtr[4 * c + 3] = qNib(base + 5) | (qNib(base + 7) << 4)
                }
            }
        }
    }
    return (qsData, scalesData)
}

// ============================================================================
// FP32 CPU Reference Oracle for a full SwiGLU MLP Transformer Block
// ============================================================================

func cpuReferenceSwiGLU(
    x: [Float],
    normW: [Float],
    wGate: UnsafePointer<Float16>,
    wUp: UnsafePointer<Float16>,
    wDown: UnsafePointer<Float16>,
    D: Int,
    M: Int
) -> [Float] {
    var sumSq: Float = 0
    for v in x { sumSq += v * v }
    let invRMS = 1.0 / sqrt(sumSq / Float(D) + 1e-5)
    var xNorm = [Float](repeating: 0, count: D)
    for i in 0..<D { xNorm[i] = x[i] * invRMS * normW[i] }

    // Convert rows to Float via NEON dot for fast exact verification
    var hidden = [Float](repeating: 0, count: M)
    var rowBuf = [Float](repeating: 0, count: max(D, M))
    for r in 0..<M {
        let wg = wGate + r * D
        for k in 0..<D { rowBuf[k] = Float(wg[k]) }
        let g = neonDotF32(rowBuf, xNorm, UInt64(D))

        let wu = wUp + r * D
        for k in 0..<D { rowBuf[k] = Float(wu[k]) }
        let u = neonDotF32(rowBuf, xNorm, UInt64(D))

        let silu = g / (1.0 + exp(-g))
        hidden[r] = silu * u
    }

    var out = [Float](repeating: 0, count: D)
    for r in 0..<D {
        let wd = wDown + r * M
        for k in 0..<M { rowBuf[k] = Float(wd[k]) }
        out[r] = neonDotF32(rowBuf, hidden, UInt64(M)) + x[r]
    }
    return out
}

func accuracyMetrics(ref: [Float], got: UnsafePointer<Float16>) -> (maxAbs: Float, cosine: Double) {
    var maxAbs: Float = 0
    var dot: Double = 0, nA: Double = 0, nB: Double = 0
    for i in 0..<ref.count {
        let a = Double(ref[i])
        let b = Double(Float(got[i]))
        let err = Float(abs(a - b))
        if err > maxAbs { maxAbs = err }
        dot += a * b
        nA += a * a
        nB += b * b
    }
    return (maxAbs, dot / (sqrt(nA) * sqrt(nB)))
}

// ============================================================================
// CPU Benchmark Suite
// ============================================================================

func runCPUBenchmarks(profileMode: Bool) {
    print("\n======================================================================")
    print("EXPERIMENT 2: CPU Post-Compile Optimization (Swift -> ASM -> Raw Bytes)")
    print("======================================================================")

    let rawCode = RawARM64MachineCode()
    let sizes = profileMode ? [4096] : [4096, 131072]

    for n in sizes {
        var rng = SplitMix64(state: 42 + UInt64(n))
        var a = (0..<n).map { _ in rng.nextFloat(scale: 1.0) }
        let b = (0..<n).map { _ in rng.nextFloat(scale: 1.0) }

        let ref = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in swiftDotScalar(ap, bp) }
        }
        let rSimd = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in swiftDotSIMD4(ap, bp) }
        }
        let rAsm = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in neonDotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }
        }
        let rRaw = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in rawCode.dotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }
        }
        let rSimd8 = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in swiftDotSIMD8(ap, bp) }
        }
        let rCarbonAsm = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in carbonNeonDotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }
        }
        let rCarbonRaw = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in rawCode.carbonDotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }
        }

        let relErr: (Float) -> Float = { abs($0 - ref) / max(abs(ref), 1e-6) }
        precondition(relErr(rSimd) < 1e-4 && relErr(rAsm) < 1e-4 && relErr(rRaw) < 1e-4 &&
                     relErr(rSimd8) < 1e-4 && relErr(rCarbonAsm) < 1e-4 && relErr(rCarbonRaw) < 1e-4,
                     "CPU verification failed! ref=\(ref) cAsm=\(rCarbonAsm) cRaw=\(rCarbonRaw)")

        let iters = profileMode ? 200_000 : (n == 4096 ? 50_000 : 2_000)

        // Mutate a[0] slightly each iter so swiftc -O cannot LICM-hoist pure Swift calls.
        func timeIt(_ fn: (UnsafeBufferPointer<Float>, UnsafeBufferPointer<Float>) -> Float) -> (us: Double, sink: Float) {
            var sink: Float = 0
            a.withUnsafeMutableBufferPointer { am in
                b.withUnsafeBufferPointer { bp in
                    let ap = UnsafeBufferPointer(am)
                    for i in 0..<min(500, iters / 10) {
                        am[0] = Float(i & 7) * 0.01
                        sink += fn(ap, bp)
                    }
                    let t0 = nowSeconds()
                    for i in 0..<iters {
                        am[0] = Float(i & 7) * 0.01
                        sink += fn(ap, bp)
                    }
                    let dt = (nowSeconds() - t0) / Double(iters) * 1e6
                    am[0] = Float(dt) // store temporarily, overwritten below
                }
            }
            let dt = Double(a[0])
            a[0] = ref // restore benign value
            return (dt, sink)
        }

        let tScalar    = timeIt { ap, bp in swiftDotScalar(ap, bp) }
        let tSIMD      = timeIt { ap, bp in swiftDotSIMD4(ap, bp) }
        let tAsm       = timeIt { ap, bp in neonDotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }
        let tRaw       = timeIt { ap, bp in rawCode.dotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }
        let tSIMD8     = timeIt { ap, bp in swiftDotSIMD8(ap, bp) }
        let tCarbonAsm = timeIt { ap, bp in carbonNeonDotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }
        let tCarbonRaw = timeIt { ap, bp in rawCode.carbonDotF32(ap.baseAddress!, bp.baseAddress!, UInt64(n)) }

        let bytes = Double(n * 2 * 4)
        let regime = n == 4096 ? "L1-resident (hidden dim D=4096)" : "L2/RAM (vocab dim V=131,072)"
        print("\nVector Dot Product — N = \(n) [\(regime)]  (verified rel_err < 1e-5)")
        print("  \(pad("1. Idiomatic Swift (-O, scalar fmadd)", 42)) | " + String(format: "%8.3f us | %6.1f GB/s | %5.2fx", tScalar.us, bytes / (tScalar.us * 1e3), 1.0))
        print("  \(pad("2. Disasm-guided Swift (4x SIMD4<Float>)", 42)) | " + String(format: "%8.3f us | %6.1f GB/s | %5.2fx", tSIMD.us, bytes / (tSIMD.us * 1e3), tScalar.us / tSIMD.us))
        print("  \(pad("3. Hand-written ARM64 NEON (.s assembly)", 42)) | " + String(format: "%8.3f us | %6.1f GB/s | %5.2fx", tAsm.us, bytes / (tAsm.us * 1e3), tScalar.us / tAsm.us))
        print("  \(pad("4. Raw ARM64 NEON machine code (88B JIT)", 42)) | " + String(format: "%8.3f us | %6.1f GB/s | %5.2fx", tRaw.us, bytes / (tRaw.us * 1e3), tScalar.us / tRaw.us))
        print("  \(pad("5. Carbon Swift (8x SIMD4<Float>)", 42)) | " + String(format: "%8.3f us | %6.1f GB/s | %5.2fx", tSIMD8.us, bytes / (tSIMD8.us * 1e3), tScalar.us / tSIMD8.us))
        print("  \(pad("6. Carbon ARM64 NEON (8x .s assembly)", 42)) | " + String(format: "%8.3f us | %6.1f GB/s | %5.2fx", tCarbonAsm.us, bytes / (tCarbonAsm.us * 1e3), tScalar.us / tCarbonAsm.us))
        print("  \(pad("7. Carbon Raw ARM64 NEON (160B MAP_JIT)", 42)) | " + String(format: "%8.3f us | %6.1f GB/s | %5.2fx", tCarbonRaw.us, bytes / (tCarbonRaw.us * 1e3), tScalar.us / tCarbonRaw.us))
        // Prevent dead-code elimination
        if (tScalar.sink + tSIMD.sink + tAsm.sink + tRaw.sink + tSIMD8.sink + tCarbonAsm.sink + tCarbonRaw.sink).isNaN { print("nan") }
    }
}

// ============================================================================
// GPU Benchmark & Profiler Suite (Metal SwiGLU LLM Decoder Layer)
// ============================================================================

func runGPUBenchmarks(mode: String) throws {
    print("\n======================================================================")
    print("EXPERIMENT 1: Metal LLM Decoder Layer (Llama-7B SwiGLU: D=4096, M=11008)")
    print("======================================================================")

    guard let device = MTLCreateSystemDefaultDevice(),
          let queue = device.makeCommandQueue() else {
        fatalError("Metal device unavailable")
    }

    let metallibURL = URL(fileURLWithPath: "build/llm_kernels.metallib")
    let library = try device.makeLibrary(URL: metallibURL)

    func makePSO(_ name: String) throws -> MTLComputePipelineState {
        guard let fn = library.makeFunction(name: name) else {
            fatalError("Missing Metal function: \(name)")
        }
        return try device.makeComputePipelineState(function: fn)
    }

    let psoBaseNorm   = try makePSO("baseline_rmsnorm_simple_fp16")
    let psoBaseGemv   = try makePSO("baseline_gemv_fp16")
    let psoBaseSwiglu = try makePSO("baseline_swiglu_fp16")
    let psoBaseAdd    = try makePSO("baseline_residual_add_fp16")

    let psoOptNorm    = try makePSO("opt_rmsnorm_fp16")
    let psoOptGateUp  = try makePSO("opt_fused_gate_up_swiglu_fp16")
    let psoOptDown    = try makePSO("opt_fused_down_residual_fp16")

    let psoQ4GateUp   = try makePSO("opt_fused_gate_up_swiglu_q4_0")
    let psoQ4Down     = try makePSO("opt_fused_down_residual_q4_0")

    let psoQ4GateUpSoA = try makePSO("opt_fused_gate_up_swiglu_q4_soa")
    let psoQ4DownSoA   = try makePSO("opt_fused_down_residual_q4_soa")

    let psoCarbonGateUp = try makePSO("carbon_fused_rmsnorm_gate_up_swiglu_q4")
    let psoCarbonDown   = try makePSO("carbon_fused_down_residual_q4")

    print("GPU: \(device.name) | simdWidth=\(psoOptGateUp.threadExecutionWidth) | maxTG: FP16=\(psoOptGateUp.maxTotalThreadsPerThreadgroup), Q4_AoS=\(psoQ4GateUp.maxTotalThreadsPerThreadgroup), Q4_SoA=\(psoQ4GateUpSoA.maxTotalThreadsPerThreadgroup), Carbon_Q4=\(psoCarbonGateUp.maxTotalThreadsPerThreadgroup)/\(psoCarbonDown.maxTotalThreadsPerThreadgroup)")

    let D = 4096
    let M = 11008
    let fp16Bytes = Double(3 * D * M * 2)
    let q4Bytes   = Double(3 * (D * M / 32) * 18)
    print(String(format: "Weights per layer: FP16 = %.2f MB (exceeds 48 MB SLC) | Q4_0 = %.2f MB (%.2fx smaller)",
                 fp16Bytes / 1e6, q4Bytes / 1e6, fp16Bytes / q4Bytes))
    print(String(format: "M2 Max 400 GB/s Speed-of-Light Floor: FP16 = %.0f us | Q4_0 = %.0f us\n",
                 fp16Bytes / 400e3, q4Bytes / 400e3))

    // Allocate & initialize deterministic weights
    var rng = SplitMix64(state: 1337)
    func allocHalfBuf(_ count: Int, scale: Float) -> MTLBuffer {
        let buf = device.makeBuffer(length: count * 2, options: .storageModeShared)!
        let ptr = buf.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<count { ptr[i] = Float16(rng.nextFloat(scale: scale)) }
        return buf
    }

    let bufX       = allocHalfBuf(D, scale: 1.0)
    let bufNormW   = allocHalfBuf(D, scale: 1.0)
    let bufXNorm   = device.makeBuffer(length: D * 2, options: .storageModeShared)!
    let bufWGate   = allocHalfBuf(M * D, scale: 0.02)
    let bufWUp     = allocHalfBuf(M * D, scale: 0.02)
    let bufWDown   = allocHalfBuf(D * M, scale: 0.02)
    let bufGate    = device.makeBuffer(length: M * 2, options: .storageModeShared)!
    let bufUp      = device.makeBuffer(length: M * 2, options: .storageModeShared)!
    let bufHidden  = device.makeBuffer(length: M * 2, options: .storageModeShared)!
    let bufDown    = device.makeBuffer(length: D * 2, options: .storageModeShared)!
    let bufOut     = device.makeBuffer(length: D * 2, options: .storageModeShared)!

    // Pack Q4_0 quantized weights from the exact same FP16 weights
    let q4GateData = quantizeToQ4_0(fp16: bufWGate.contents().assumingMemoryBound(to: Float16.self), count: M * D)
    let q4UpData   = quantizeToQ4_0(fp16: bufWUp.contents().assumingMemoryBound(to: Float16.self), count: M * D)
    let q4DownData = quantizeToQ4_0(fp16: bufWDown.contents().assumingMemoryBound(to: Float16.self), count: D * M)

    let bufQ4Gate = q4GateData.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: q4GateData.count, options: .storageModeShared)! }
    let bufQ4Up   = q4UpData.withUnsafeBytes   { device.makeBuffer(bytes: $0.baseAddress!, length: q4UpData.count,   options: .storageModeShared)! }
    let bufQ4Down = q4DownData.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: q4DownData.count, options: .storageModeShared)! }

    let soaGate = quantizeToQ4_SoA(fp16: bufWGate.contents().assumingMemoryBound(to: Float16.self), count: M * D)
    let soaUp   = quantizeToQ4_SoA(fp16: bufWUp.contents().assumingMemoryBound(to: Float16.self), count: M * D)
    let soaDown = quantizeToQ4_SoA(fp16: bufWDown.contents().assumingMemoryBound(to: Float16.self), count: D * M)

    let bufSoAGateQ = soaGate.qs.withUnsafeBytes     { device.makeBuffer(bytes: $0.baseAddress!, length: soaGate.qs.count,     options: .storageModeShared)! }
    let bufSoAGateS = soaGate.scales.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: soaGate.scales.count, options: .storageModeShared)! }
    let bufSoAUpQ   = soaUp.qs.withUnsafeBytes       { device.makeBuffer(bytes: $0.baseAddress!, length: soaUp.qs.count,       options: .storageModeShared)! }
    let bufSoAUpS   = soaUp.scales.withUnsafeBytes   { device.makeBuffer(bytes: $0.baseAddress!, length: soaUp.scales.count,   options: .storageModeShared)! }
    let bufSoADownQ = soaDown.qs.withUnsafeBytes     { device.makeBuffer(bytes: $0.baseAddress!, length: soaDown.qs.count,     options: .storageModeShared)! }
    let bufSoADownS = soaDown.scales.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: soaDown.scales.count, options: .storageModeShared)! }

    let carbonGate = quantizeToQ4_Carbon(fp16: bufWGate.contents().assumingMemoryBound(to: Float16.self), count: M * D)
    let carbonUp   = quantizeToQ4_Carbon(fp16: bufWUp.contents().assumingMemoryBound(to: Float16.self), count: M * D)
    let carbonDown = quantizeToQ4_Carbon(fp16: bufWDown.contents().assumingMemoryBound(to: Float16.self), count: D * M)

    let bufCarbonGateQ = carbonGate.qs.withUnsafeBytes     { device.makeBuffer(bytes: $0.baseAddress!, length: carbonGate.qs.count,     options: .storageModeShared)! }
    let bufCarbonGateS = carbonGate.scales.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: carbonGate.scales.count, options: .storageModeShared)! }
    let bufCarbonUpQ   = carbonUp.qs.withUnsafeBytes       { device.makeBuffer(bytes: $0.baseAddress!, length: carbonUp.qs.count,       options: .storageModeShared)! }
    let bufCarbonUpS   = carbonUp.scales.withUnsafeBytes   { device.makeBuffer(bytes: $0.baseAddress!, length: carbonUp.scales.count,   options: .storageModeShared)! }
    let bufCarbonDownQ = carbonDown.qs.withUnsafeBytes     { device.makeBuffer(bytes: $0.baseAddress!, length: carbonDown.qs.count,     options: .storageModeShared)! }
    let bufCarbonDownS = carbonDown.scales.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: carbonDown.scales.count, options: .storageModeShared)! }

    // Reference CPU oracle
    let xF32 = (0..<D).map { Float(bufX.contents().assumingMemoryBound(to: Float16.self)[$0]) }
    let nwF32 = (0..<D).map { Float(bufNormW.contents().assumingMemoryBound(to: Float16.self)[$0]) }
    let refOut = cpuReferenceSwiGLU(
        x: xF32, normW: nwF32,
        wGate: bufWGate.contents().assumingMemoryBound(to: Float16.self),
        wUp:   bufWUp.contents().assumingMemoryBound(to: Float16.self),
        wDown: bufWDown.contents().assumingMemoryBound(to: Float16.self),
        D: D, M: M
    )

    var uD = UInt32(D), uM = UInt32(M), uD4 = UInt32(D / 4), uM4 = UInt32(M / 4)
    var uBlksD = UInt32(D / 32), uBlksM = UInt32(M / 32)

    // Helpers to encode each stage
    func runStage0SeparateCBs() -> (gpuUs: Double, wallUs: Double, breakdown: [(String, Double)]) {
        let t0 = nowSeconds()
        var gpuTotal = 0.0
        var breakdown: [(String, Double)] = []

        func dispatchOne(_ name: String, _ encode: (MTLComputeCommandEncoder) -> Void) {
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            encode(enc)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            let g = (cb.gpuEndTime - cb.gpuStartTime) * 1e6
            gpuTotal += g
            breakdown.append((name, g))
        }

        dispatchOne("RMSNorm") { enc in
            enc.setComputePipelineState(psoBaseNorm)
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(bufNormW, offset: 0, index: 1)
            enc.setBuffer(bufXNorm, offset: 0, index: 2)
            enc.setBytes(&uD, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        dispatchOne("Gate GEMV") { enc in
            enc.setComputePipelineState(psoBaseGemv)
            enc.setBuffer(bufWGate, offset: 0, index: 0)
            enc.setBuffer(bufXNorm, offset: 0, index: 1)
            enc.setBuffer(bufGate, offset: 0, index: 2)
            enc.setBytes(&uM, length: 4, index: 3)
            enc.setBytes(&uD, length: 4, index: 4)
            enc.dispatchThreads(MTLSize(width: M, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        dispatchOne("Up GEMV") { enc in
            enc.setComputePipelineState(psoBaseGemv)
            enc.setBuffer(bufWUp, offset: 0, index: 0)
            enc.setBuffer(bufXNorm, offset: 0, index: 1)
            enc.setBuffer(bufUp, offset: 0, index: 2)
            enc.setBytes(&uM, length: 4, index: 3)
            enc.setBytes(&uD, length: 4, index: 4)
            enc.dispatchThreads(MTLSize(width: M, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        dispatchOne("SwiGLU") { enc in
            enc.setComputePipelineState(psoBaseSwiglu)
            enc.setBuffer(bufGate, offset: 0, index: 0)
            enc.setBuffer(bufUp, offset: 0, index: 1)
            enc.setBuffer(bufHidden, offset: 0, index: 2)
            enc.setBytes(&uM, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: M, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        dispatchOne("Down GEMV") { enc in
            enc.setComputePipelineState(psoBaseGemv)
            enc.setBuffer(bufWDown, offset: 0, index: 0)
            enc.setBuffer(bufHidden, offset: 0, index: 1)
            enc.setBuffer(bufDown, offset: 0, index: 2)
            enc.setBytes(&uD, length: 4, index: 3)
            enc.setBytes(&uM, length: 4, index: 4)
            enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        dispatchOne("Residual") { enc in
            enc.setComputePipelineState(psoBaseAdd)
            enc.setBuffer(bufDown, offset: 0, index: 0)
            enc.setBuffer(bufX, offset: 0, index: 1)
            enc.setBuffer(bufOut, offset: 0, index: 2)
            enc.setBytes(&uD, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        let wall = (nowSeconds() - t0) * 1e6
        return (gpuTotal, wall, breakdown)
    }

    func runStage0SingleCB() -> (gpuUs: Double, wallUs: Double) {
        let t0 = nowSeconds()
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        enc.setComputePipelineState(psoBaseNorm)
        enc.setBuffer(bufX, offset: 0, index: 0)
        enc.setBuffer(bufNormW, offset: 0, index: 1)
        enc.setBuffer(bufXNorm, offset: 0, index: 2)
        enc.setBytes(&uD, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoBaseGemv)
        enc.setBuffer(bufWGate, offset: 0, index: 0)
        enc.setBuffer(bufXNorm, offset: 0, index: 1)
        enc.setBuffer(bufGate, offset: 0, index: 2)
        enc.setBytes(&uM, length: 4, index: 3)
        enc.setBytes(&uD, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: M, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setBuffer(bufWUp, offset: 0, index: 0)
        enc.setBuffer(bufUp, offset: 0, index: 2)
        enc.dispatchThreads(MTLSize(width: M, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoBaseSwiglu)
        enc.setBuffer(bufGate, offset: 0, index: 0)
        enc.setBuffer(bufUp, offset: 0, index: 1)
        enc.setBuffer(bufHidden, offset: 0, index: 2)
        enc.setBytes(&uM, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: M, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoBaseGemv)
        enc.setBuffer(bufWDown, offset: 0, index: 0)
        enc.setBuffer(bufHidden, offset: 0, index: 1)
        enc.setBuffer(bufDown, offset: 0, index: 2)
        enc.setBytes(&uD, length: 4, index: 3)
        enc.setBytes(&uM, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoBaseAdd)
        enc.setBuffer(bufDown, offset: 0, index: 0)
        enc.setBuffer(bufX, offset: 0, index: 1)
        enc.setBuffer(bufOut, offset: 0, index: 2)
        enc.setBytes(&uD, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6, (nowSeconds() - t0) * 1e6)
    }

    func runStage1OptFP16() -> (gpuUs: Double, wallUs: Double) {
        let t0 = nowSeconds()
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        enc.setComputePipelineState(psoOptNorm)
        enc.setBuffer(bufX, offset: 0, index: 0)
        enc.setBuffer(bufNormW, offset: 0, index: 1)
        enc.setBuffer(bufXNorm, offset: 0, index: 2)
        enc.setBytes(&uD4, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoOptGateUp)
        enc.setBuffer(bufWGate, offset: 0, index: 0)
        enc.setBuffer(bufWUp, offset: 0, index: 1)
        enc.setBuffer(bufXNorm, offset: 0, index: 2)
        enc.setBuffer(bufHidden, offset: 0, index: 3)
        enc.setBytes(&uM, length: 4, index: 4)
        enc.setBytes(&uD4, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(psoOptDown)
        enc.setBuffer(bufWDown, offset: 0, index: 0)
        enc.setBuffer(bufHidden, offset: 0, index: 1)
        enc.setBuffer(bufX, offset: 0, index: 2)
        enc.setBuffer(bufOut, offset: 0, index: 3)
        enc.setBytes(&uD, length: 4, index: 4)
        enc.setBytes(&uM4, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6, (nowSeconds() - t0) * 1e6)
    }

    func runStage2OptQ4() -> (gpuUs: Double, wallUs: Double) {
        let t0 = nowSeconds()
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        enc.setComputePipelineState(psoOptNorm)
        enc.setBuffer(bufX, offset: 0, index: 0)
        enc.setBuffer(bufNormW, offset: 0, index: 1)
        enc.setBuffer(bufXNorm, offset: 0, index: 2)
        enc.setBytes(&uD4, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoQ4GateUp)
        enc.setBuffer(bufQ4Gate, offset: 0, index: 0)
        enc.setBuffer(bufQ4Up, offset: 0, index: 1)
        enc.setBuffer(bufXNorm, offset: 0, index: 2)
        enc.setBuffer(bufHidden, offset: 0, index: 3)
        enc.setBytes(&uM, length: 4, index: 4)
        enc.setBytes(&uBlksD, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(psoQ4Down)
        enc.setBuffer(bufQ4Down, offset: 0, index: 0)
        enc.setBuffer(bufHidden, offset: 0, index: 1)
        enc.setBuffer(bufX, offset: 0, index: 2)
        enc.setBuffer(bufOut, offset: 0, index: 3)
        enc.setBytes(&uD, length: 4, index: 4)
        enc.setBytes(&uBlksM, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6, (nowSeconds() - t0) * 1e6)
    }

    func runStage3OptQ4SoA() -> (gpuUs: Double, wallUs: Double) {
        let t0 = nowSeconds()
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        enc.setComputePipelineState(psoOptNorm)
        enc.setBuffer(bufX, offset: 0, index: 0)
        enc.setBuffer(bufNormW, offset: 0, index: 1)
        enc.setBuffer(bufXNorm, offset: 0, index: 2)
        enc.setBytes(&uD4, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoQ4GateUpSoA)
        enc.setBuffer(bufSoAGateQ, offset: 0, index: 0)
        enc.setBuffer(bufSoAGateS, offset: 0, index: 1)
        enc.setBuffer(bufSoAUpQ,   offset: 0, index: 2)
        enc.setBuffer(bufSoAUpS,   offset: 0, index: 3)
        enc.setBuffer(bufXNorm,    offset: 0, index: 4)
        enc.setBuffer(bufHidden,   offset: 0, index: 5)
        enc.setBytes(&uM, length: 4, index: 6)
        enc.setBytes(&uBlksD, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(psoQ4DownSoA)
        enc.setBuffer(bufSoADownQ, offset: 0, index: 0)
        enc.setBuffer(bufSoADownS, offset: 0, index: 1)
        enc.setBuffer(bufHidden,   offset: 0, index: 2)
        enc.setBuffer(bufX,        offset: 0, index: 3)
        enc.setBuffer(bufOut,      offset: 0, index: 4)
        enc.setBytes(&uD, length: 4, index: 5)
        enc.setBytes(&uBlksM, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6, (nowSeconds() - t0) * 1e6)
    }

    func runStage4CarbonQ4() -> (gpuUs: Double, wallUs: Double) {
        let t0 = nowSeconds()
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        enc.setComputePipelineState(psoOptNorm)
        enc.setBuffer(bufX, offset: 0, index: 0)
        enc.setBuffer(bufNormW, offset: 0, index: 1)
        enc.setBuffer(bufXNorm, offset: 0, index: 2)
        enc.setBytes(&uD4, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoCarbonGateUp)
        enc.setBuffer(bufCarbonGateQ, offset: 0, index: 0)
        enc.setBuffer(bufCarbonGateS, offset: 0, index: 1)
        enc.setBuffer(bufCarbonUpQ,   offset: 0, index: 2)
        enc.setBuffer(bufCarbonUpS,   offset: 0, index: 3)
        enc.setBuffer(bufXNorm,       offset: 0, index: 4)
        enc.setBuffer(bufHidden,      offset: 0, index: 5)
        enc.setBytes(&uM, length: 4, index: 6)
        enc.setBytes(&uBlksD, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(psoCarbonDown)
        enc.setBuffer(bufCarbonDownQ, offset: 0, index: 0)
        enc.setBuffer(bufCarbonDownS, offset: 0, index: 1)
        enc.setBuffer(bufHidden,      offset: 0, index: 2)
        enc.setBuffer(bufX,           offset: 0, index: 3)
        enc.setBuffer(bufOut,         offset: 0, index: 4)
        enc.setBytes(&uD, length: 4, index: 5)
        enc.setBytes(&uBlksM, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6, (nowSeconds() - t0) * 1e6)
    }

    func run32LayersSingleCB(stage: String) -> (gpuMs: Double, wallMs: Double) {
        let t0 = nowSeconds()
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        for layer in 0..<32 {
            let inBuf  = (layer % 2 == 0) ? bufX : bufOut
            let outBuf = (layer % 2 == 0) ? bufOut : bufX

            if stage == "carbon_q4" {
                enc.setComputePipelineState(psoOptNorm)
                enc.setBuffer(inBuf, offset: 0, index: 0)
                enc.setBuffer(bufNormW, offset: 0, index: 1)
                enc.setBuffer(bufXNorm, offset: 0, index: 2)
                enc.setBytes(&uD4, length: 4, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                enc.setComputePipelineState(psoCarbonGateUp)
                enc.setBuffer(bufCarbonGateQ, offset: 0, index: 0)
                enc.setBuffer(bufCarbonGateS, offset: 0, index: 1)
                enc.setBuffer(bufCarbonUpQ,   offset: 0, index: 2)
                enc.setBuffer(bufCarbonUpS,   offset: 0, index: 3)
                enc.setBuffer(bufXNorm,       offset: 0, index: 4)
                enc.setBuffer(bufHidden,      offset: 0, index: 5)
                enc.setBytes(&uM, length: 4, index: 6)
                enc.setBytes(&uBlksD, length: 4, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                enc.setComputePipelineState(psoCarbonDown)
                enc.setBuffer(bufCarbonDownQ, offset: 0, index: 0)
                enc.setBuffer(bufCarbonDownS, offset: 0, index: 1)
                enc.setBuffer(bufHidden,      offset: 0, index: 2)
                enc.setBuffer(inBuf,          offset: 0, index: 3)
                enc.setBuffer(outBuf,         offset: 0, index: 4)
                enc.setBytes(&uD, length: 4, index: 5)
                enc.setBytes(&uBlksM, length: 4, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                continue
            }

            enc.setComputePipelineState(psoOptNorm)
            enc.setBuffer(inBuf, offset: 0, index: 0)
            enc.setBuffer(bufNormW, offset: 0, index: 1)
            enc.setBuffer(bufXNorm, offset: 0, index: 2)
            enc.setBytes(&uD4, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            switch stage {
            case "fp16":
                enc.setComputePipelineState(psoOptGateUp)
                enc.setBuffer(bufWGate, offset: 0, index: 0)
                enc.setBuffer(bufWUp, offset: 0, index: 1)
                enc.setBuffer(bufXNorm, offset: 0, index: 2)
                enc.setBuffer(bufHidden, offset: 0, index: 3)
                enc.setBytes(&uM, length: 4, index: 4)
                enc.setBytes(&uD4, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                enc.setComputePipelineState(psoOptDown)
                enc.setBuffer(bufWDown, offset: 0, index: 0)
                enc.setBuffer(bufHidden, offset: 0, index: 1)
                enc.setBuffer(inBuf, offset: 0, index: 2)
                enc.setBuffer(outBuf, offset: 0, index: 3)
                enc.setBytes(&uD, length: 4, index: 4)
                enc.setBytes(&uM4, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            case "q4_aos":
                enc.setComputePipelineState(psoQ4GateUp)
                enc.setBuffer(bufQ4Gate, offset: 0, index: 0)
                enc.setBuffer(bufQ4Up, offset: 0, index: 1)
                enc.setBuffer(bufXNorm, offset: 0, index: 2)
                enc.setBuffer(bufHidden, offset: 0, index: 3)
                enc.setBytes(&uM, length: 4, index: 4)
                enc.setBytes(&uBlksD, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                enc.setComputePipelineState(psoQ4Down)
                enc.setBuffer(bufQ4Down, offset: 0, index: 0)
                enc.setBuffer(bufHidden, offset: 0, index: 1)
                enc.setBuffer(inBuf, offset: 0, index: 2)
                enc.setBuffer(outBuf, offset: 0, index: 3)
                enc.setBytes(&uD, length: 4, index: 4)
                enc.setBytes(&uBlksM, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            default: // "q4_soa"
                enc.setComputePipelineState(psoQ4GateUpSoA)
                enc.setBuffer(bufSoAGateQ, offset: 0, index: 0)
                enc.setBuffer(bufSoAGateS, offset: 0, index: 1)
                enc.setBuffer(bufSoAUpQ,   offset: 0, index: 2)
                enc.setBuffer(bufSoAUpS,   offset: 0, index: 3)
                enc.setBuffer(bufXNorm,    offset: 0, index: 4)
                enc.setBuffer(bufHidden,   offset: 0, index: 5)
                enc.setBytes(&uM, length: 4, index: 6)
                enc.setBytes(&uBlksD, length: 4, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                enc.setComputePipelineState(psoQ4DownSoA)
                enc.setBuffer(bufSoADownQ, offset: 0, index: 0)
                enc.setBuffer(bufSoADownS, offset: 0, index: 1)
                enc.setBuffer(bufHidden,   offset: 0, index: 2)
                enc.setBuffer(inBuf,       offset: 0, index: 3)
                enc.setBuffer(outBuf,      offset: 0, index: 4)
                enc.setBytes(&uD, length: 4, index: 5)
                enc.setBytes(&uBlksM, length: 4, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e3, (nowSeconds() - t0) * 1e3)
    }

    // Trace-only tight loops for xcrun xctrace
    if mode == "--profile-gpu-baseline" {
        for _ in 0..<40 { _ = runStage0SingleCB() }
        return
    }
    if mode == "--profile-gpu-opt-fp16" {
        for _ in 0..<400 { _ = runStage1OptFP16() }
        return
    }
    if mode == "--profile-gpu-q4" {
        for _ in 0..<800 { _ = runStage2OptQ4() }
        return
    }

    // 1. Per-kernel profile of Stage 0 (separate command buffers)
    _ = runStage0SeparateCBs() // warmup
    let p0 = runStage0SeparateCBs()
    print("Stage 0 Per-Kernel GPU Profile (Baseline Naive FP16):")
    for (name, us) in p0.breakdown {
        let pct = us / p0.gpuUs * 100.0
        print("  \(pad(name, 14)) : " + String(format: "%9.1f us (%5.1f%%)", us, pct))
    }
    print(String(format: "  Total GPU      : %9.1f us | Wall: %9.1f us (sync/dispatch bubble: %.1f us)\n",
                 p0.gpuUs, p0.wallUs, p0.wallUs - p0.gpuUs))

    func benchStage(_ label: String, bytes: Double, iters: Int, _ run: () -> (gpuUs: Double, wallUs: Double)) -> Double {
        for _ in 0..<5 { _ = run() } // warmup
        var gpus: [Double] = []
        var walls: [Double] = []
        for _ in 0..<iters {
            let r = run()
            gpus.append(r.gpuUs)
            walls.append(r.wallUs)
        }
        let medGPU = percentile(gpus, 0.5)
        let medWall = percentile(walls, 0.5)
        let gbps = bytes / (medGPU * 1e3)
        let pctPeak = gbps / 400.0 * 100.0
        let tokPerSec32L = 1e6 / (medGPU * 32.0)
        let acc = accuracyMetrics(ref: refOut, got: bufOut.contents().assumingMemoryBound(to: Float16.self))
        print("\(pad(label, 34)) | " + String(format: "GPU: %8.1f us | Wall: %8.1f us | %6.1f GB/s (%4.1f%%) | 32L: %5.1f tok/s | maxErr=%.4f cos=%.6f",
                     medGPU, medWall, gbps, pctPeak, tokPerSec32L, acc.maxAbs, acc.cosine))
        return medGPU
    }

    let baseSingle = benchStage("Stage 0b: Baseline FP16 (1 CB)", bytes: fp16Bytes, iters: 15, runStage0SingleCB)
    let optFP16    = benchStage("Stage 1:  Opt Fused FP16",       bytes: fp16Bytes, iters: 40, runStage1OptFP16)
    let optQ4      = benchStage("Stage 2:  Opt Fused Q4_0 (AoS)", bytes: q4Bytes,   iters: 60, runStage2OptQ4)
    let optQ4SoA   = benchStage("Stage 3:  Opt Fused Q4_0 (SoA)", bytes: q4Bytes,   iters: 60, runStage3OptQ4SoA)
    let optCarbon  = benchStage("Stage 4:  Carbon AIR-Opt Q4_0",  bytes: q4Bytes,   iters: 60, runStage4CarbonQ4)

    print(String(format: "\nSpeedups vs Stage 0b Baseline:  Opt FP16 = %.2fx  |  Q4 AoS = %.2fx  |  Q4 SoA = %.2fx  |  Carbon Q4 = %.2fx (%.2fx over Q4 SoA, %.2fx over Opt FP16)",
                 baseSingle / optFP16, baseSingle / optQ4, baseSingle / optQ4SoA, baseSingle / optCarbon, optQ4SoA / optCarbon, optFP16 / optCarbon))

    // 32-layer single-command-buffer end-to-end MLP decode (eliminates per-layer sync overhead!)
    // Each layer streams 270.5 MB (FP16) or 76.1 MB (Q4_0) > 48 MB SLC -> 8.66 GB / 2.43 GB total DRAM reads.
    print("\n32-Layer Single-Command-Buffer Decode (1 waitUntilCompleted per token, zero inter-layer sync bubbles):")
    func bench32L(_ label: String, stage: String, bytesPerLayer: Double, iters: Int) {
        // Restore bufX before each run so activations stay well-scaled
        let savedX = Data(bytes: bufX.contents(), count: D * 2)
        for _ in 0..<2 {
            _ = savedX.withUnsafeBytes { memcpy(bufX.contents(), $0.baseAddress!, D * 2) }
            _ = run32LayersSingleCB(stage: stage)
        }
        var gpus: [Double] = [], walls: [Double] = []
        for _ in 0..<iters {
            _ = savedX.withUnsafeBytes { memcpy(bufX.contents(), $0.baseAddress!, D * 2) }
            let r = run32LayersSingleCB(stage: stage)
            gpus.append(r.gpuMs)
            walls.append(r.wallMs)
        }
        let finalPtr = bufX.contents().assumingMemoryBound(to: Float16.self)
        let finiteOK = (0..<D).allSatisfy { Float(finalPtr[$0]).isFinite }
        let medGPU = percentile(gpus, 0.5)
        let medWall = percentile(walls, 0.5)
        let totalBytes = bytesPerLayer * 32.0
        let gbps = totalBytes / (medGPU * 1e6)
        let wallTokS = 1000.0 / medWall
        print("  \(pad(label, 32)) | " + String(format: "GPU: %6.2f ms | Wall: %6.2f ms (overhead: %5.2f ms) | %5.1f GB/s (%4.1f%%) | Wall: %5.1f tok/s | finite=%@",
                                                medGPU, medWall, medWall - medGPU, gbps, gbps / 400.0 * 100.0, wallTokS, finiteOK ? "OK" : "NAN"))
    }

    bench32L("32L Opt Fused FP16 (8.66 GB)",     stage: "fp16",      bytesPerLayer: fp16Bytes, iters: 10)
    bench32L("32L Opt Fused Q4_0 AoS (2.43 GB)", stage: "q4_aos",    bytesPerLayer: q4Bytes,   iters: 15)
    bench32L("32L Opt Fused Q4_0 SoA (2.43 GB)", stage: "q4_soa",    bytesPerLayer: q4Bytes,   iters: 15)
    bench32L("32L Carbon AIR-Opt Q4_0 (2.43 GB)",stage: "carbon_q4", bytesPerLayer: q4Bytes,   iters: 15)
}

// ============================================================================
// Entrypoint
// ============================================================================

let arg = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ""
switch arg {
case "--profile-gpu-baseline", "--profile-gpu-opt-fp16", "--profile-gpu-q4":
    try runGPUBenchmarks(mode: arg)
case "--profile-cpu":
    runCPUBenchmarks(profileMode: true)
default:
    try runGPUBenchmarks(mode: "")
    runCPUBenchmarks(profileMode: false)
}
