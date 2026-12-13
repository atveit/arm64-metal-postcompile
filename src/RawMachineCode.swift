import Foundation
import Darwin

/// Hand-encoded ARM64 NEON SIMD machine code (zero compiler, zero assembler).
/// Maps raw machine-code bytes directly into a macOS MAP_JIT page on Apple Silicon.
final class RawARM64MachineCode {
    typealias DotFn = @convention(c) (UnsafePointer<Float>, UnsafePointer<Float>, UInt64) -> Float

    private let buffer: UnsafeMutableRawPointer
    private let pageSize: Int = 4096
    let dotF32: DotFn
    let carbonDotF32: DotFn

    /// Stage 1 (88 bytes, 22 opcodes): 4-accumulator NEON SIMD dot product (16 floats/iter)
    /// using post-index ldp.
    static let dotF32Opcodes: [UInt32] = [
        0x6E201C00, // eor   v0.16b, v0.16b, v0.16b
        0x6E211C21, // eor   v1.16b, v1.16b, v1.16b
        0x6E221C42, // eor   v2.16b, v2.16b, v2.16b
        0x6E231C63, // eor   v3.16b, v3.16b, v3.16b
        0xD344FC43, // lsr   x3, x2, #4
        0xB4000163, // cbz   x3, +44 (reduce)
        0xACC11404, // ldp   q4,  q5,  [x0], #32
        0xACC11C26, // ldp   q6,  q7,  [x1], #32
        0x4E26CC80, // fmla  v0.4s, v4.4s, v6.4s
        0x4E27CCA1, // fmla  v1.4s, v5.4s, v7.4s
        0xACC14410, // ldp   q16, q17, [x0], #32
        0xACC14C32, // ldp   q18, q19, [x1], #32
        0x4E32CE02, // fmla  v2.4s, v16.4s, v18.4s
        0x4E33CE23, // fmla  v3.4s, v17.4s, v19.4s
        0xF1000463, // subs  x3, x3, #1
        0x54FFFEE1, // b.ne  -36 (loop)
        0x4E21D400, // fadd  v0.4s, v0.4s, v1.4s
        0x4E23D442, // fadd  v2.4s, v2.4s, v3.4s
        0x4E22D400, // fadd  v0.4s, v0.4s, v2.4s
        0x6E20D400, // faddp v0.4s, v0.4s, v0.4s
        0x7E30D800, // faddp s0, v0.2s
        0xD65F03C0, // ret
    ]

    /// Stage 4 Carbon (160 bytes, 40 opcodes): 8-accumulator NEON SIMD dot product
    /// (32 floats = 256 bytes/iter) with signed base+offset ldp into q16..q31
    /// (eliminates post-index pointer writeback stalls and halves loop branch overhead).
    static let carbonDotF32Opcodes: [UInt32] = [
        0x6E201C00, // eor   v0.16b, v0.16b, v0.16b
        0x6E211C21, // eor   v1.16b, v1.16b, v1.16b
        0x6E221C42, // eor   v2.16b, v2.16b, v2.16b
        0x6E231C63, // eor   v3.16b, v3.16b, v3.16b
        0x6E241C84, // eor   v4.16b, v4.16b, v4.16b
        0x6E251CA5, // eor   v5.16b, v5.16b, v5.16b
        0x6E261CC6, // eor   v6.16b, v6.16b, v6.16b
        0x6E271CE7, // eor   v7.16b, v7.16b, v7.16b
        0xD345FC43, // lsr   x3, x2, #5
        0xB40002A3, // cbz   x3, +84 (reduce)
        0xAD404410, // ldp   q16, q17, [x0]
        0xAD406438, // ldp   q24, q25, [x1]
        0xAD414C12, // ldp   q18, q19, [x0, #32]
        0xAD416C3A, // ldp   q26, q27, [x1, #32]
        0x4E38CE00, // fmla  v0.4s, v16.4s, v24.4s
        0x4E39CE21, // fmla  v1.4s, v17.4s, v25.4s
        0xAD425414, // ldp   q20, q21, [x0, #64]
        0xAD42743C, // ldp   q28, q29, [x1, #64]
        0x4E3ACE42, // fmla  v2.4s, v18.4s, v26.4s
        0x4E3BCE63, // fmla  v3.4s, v19.4s, v27.4s
        0xAD435C16, // ldp   q22, q23, [x0, #96]
        0xAD437C3E, // ldp   q30, q31, [x1, #96]
        0x4E3CCE84, // fmla  v4.4s, v20.4s, v28.4s
        0x4E3DCEA5, // fmla  v5.4s, v21.4s, v29.4s
        0x4E3ECEC6, // fmla  v6.4s, v22.4s, v30.4s
        0x4E3FCEE7, // fmla  v7.4s, v23.4s, v31.4s
        0x91020000, // add   x0, x0, #128
        0x91020021, // add   x1, x1, #128
        0xF1000463, // subs  x3, x3, #1
        0x54FFFDA1, // b.ne  -76 (loop)
        0x4E21D400, // fadd  v0.4s, v0.4s, v1.4s
        0x4E23D442, // fadd  v2.4s, v2.4s, v3.4s
        0x4E25D484, // fadd  v4.4s, v4.4s, v5.4s
        0x4E27D4C6, // fadd  v6.4s, v6.4s, v7.4s
        0x4E22D400, // fadd  v0.4s, v0.4s, v2.4s
        0x4E26D484, // fadd  v4.4s, v4.4s, v6.4s
        0x4E24D400, // fadd  v0.4s, v0.4s, v4.4s
        0x6E20D400, // faddp v0.4s, v0.4s, v0.4s
        0x7E30D800, // faddp s0, v0.2s
        0xD65F03C0, // ret
    ]

    init() {
        let prot = PROT_READ | PROT_WRITE | PROT_EXEC
        let flags = MAP_PRIVATE | MAP_ANON | MAP_JIT
        guard let ptr = mmap(nil, pageSize, prot, flags, -1, 0), ptr != MAP_FAILED else {
            fatalError("mmap(MAP_JIT) failed: \(errno)")
        }
        self.buffer = ptr

        let off2 = 256 // 256-byte aligned offset for second JIT function
        pthread_jit_write_protect_np(0)
        _ = Self.dotF32Opcodes.withUnsafeBytes { raw in
            memcpy(ptr, raw.baseAddress!, raw.count)
        }
        _ = Self.carbonDotF32Opcodes.withUnsafeBytes { raw in
            memcpy(ptr.advanced(by: off2), raw.baseAddress!, raw.count)
        }
        pthread_jit_write_protect_np(1)
        sys_icache_invalidate(ptr, 512)

        self.dotF32 = unsafeBitCast(ptr, to: DotFn.self)
        self.carbonDotF32 = unsafeBitCast(ptr.advanced(by: off2), to: DotFn.self)
    }

    deinit {
        munmap(buffer, pageSize)
    }
}
