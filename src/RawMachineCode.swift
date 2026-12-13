import Foundation
import Darwin

/// Hand-encoded ARM64 NEON SIMD machine code (zero compiler, zero assembler).
/// Maps 88 raw bytes directly into a macOS MAP_JIT page and executes on Apple Silicon.
final class RawARM64MachineCode {
    typealias DotFn = @convention(c) (UnsafePointer<Float>, UnsafePointer<Float>, UInt64) -> Float

    private let buffer: UnsafeMutableRawPointer
    private let pageSize: Int = 4096
    let dotF32: DotFn

    /// 22 hand-encoded 32-bit AArch64 instructions implementing a 4-accumulator
    /// NEON SIMD dot product (16 floats/iter) for n divisible by 16.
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

    init() {
        let prot = PROT_READ | PROT_WRITE | PROT_EXEC
        let flags = MAP_PRIVATE | MAP_ANON | MAP_JIT
        guard let ptr = mmap(nil, pageSize, prot, flags, -1, 0), ptr != MAP_FAILED else {
            fatalError("mmap(MAP_JIT) failed: \(errno)")
        }
        self.buffer = ptr

        pthread_jit_write_protect_np(0)
        _ = Self.dotF32Opcodes.withUnsafeBytes { raw in
            memcpy(ptr, raw.baseAddress!, raw.count)
        }
        pthread_jit_write_protect_np(1)
        sys_icache_invalidate(ptr, Self.dotF32Opcodes.count * MemoryLayout<UInt32>.stride)

        self.dotF32 = unsafeBitCast(ptr, to: DotFn.self)
    }

    deinit {
        munmap(buffer, pageSize)
    }
}
