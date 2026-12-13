// Hand-written ARM64 NEON SIMD kernels for Apple Silicon (M2 Max)
// Linked directly into Swift via @_silgen_name.
//
// Post-disassembly optimization:
//   Uses base+offset ldp ([x0], [x0, #32]) with a single add #64 per iteration
//   instead of back-to-back post-index ldp [x0], #32, removing the address
//   writeback dependency between paired loads on M2 Firestorm, while keeping
//   a tight 5-instruction fadd/faddp horizontal reduction.

.text
.align 4

// float neon_dot_f32(const float* a [x0], const float* b [x1], uint64_t n [x2])
.globl _neon_dot_f32
_neon_dot_f32:
    eor     v0.16b, v0.16b, v0.16b
    eor     v1.16b, v1.16b, v1.16b
    eor     v2.16b, v2.16b, v2.16b
    eor     v3.16b, v3.16b, v3.16b

    lsr     x3, x2, #4              // chunks = n / 16
    cbz     x3, .Ldot_reduce

.Ldot_loop:
    ldp     q4,  q5,  [x0]
    ldp     q6,  q7,  [x1]
    ldp     q16, q17, [x0, #32]
    ldp     q18, q19, [x1, #32]
    fmla    v0.4s, v4.4s,  v6.4s
    fmla    v1.4s, v5.4s,  v7.4s
    fmla    v2.4s, v16.4s, v18.4s
    fmla    v3.4s, v17.4s, v19.4s
    add     x0, x0, #64
    add     x1, x1, #64
    subs    x3, x3, #1
    b.ne    .Ldot_loop

.Ldot_reduce:
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s

    // Scalar tail for n % 16
    and     x4, x2, #15
    cbz     x4, .Ldot_done
.Ldot_tail:
    ldr     s4, [x0], #4
    ldr     s5, [x1], #4
    fmadd   s0, s4, s5, s0
    subs    x4, x4, #1
    b.ne    .Ldot_tail
.Ldot_done:
    ret
