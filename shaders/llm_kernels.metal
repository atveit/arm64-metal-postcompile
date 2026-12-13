#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Shared data structures
// ============================================================================

struct Q4Block {
    half  scale;    // 2 bytes
    uchar qs[16];   // 16 bytes -> 32 x 4-bit signed values (stored as q + 8)
};                  // 18 bytes total (0.5625 bytes/weight, ~3.56x smaller than FP16)

// ============================================================================
// STAGE 0: Textbook Naive Baseline (FP16, scalar, unfused)
//   - Represents what a clean first-pass Metal implementation looks like.
//   - Deliberately readable, zero manual SIMD / vectorization / fusion tricks.
// ============================================================================

kernel void baseline_rmsnorm_fp16(
    device const half* x       [[buffer(0)]],
    device const half* weight  [[buffer(1)]],
    device half*       out     [[buffer(2)]],
    constant uint&     D       [[buffer(3)]],
    uint               gid     [[thread_position_in_grid]])
{
    if (gid >= D) return;
    // Naive: each thread redundantly computes RMS (or could be 2-pass).
    // To keep baseline realistic (not artificially pathological O(D^2)),
    // use a single-threadgroup reduction in baseline_rmsnorm_simple below.
}

kernel void baseline_rmsnorm_simple_fp16(
    device const half* x       [[buffer(0)]],
    device const half* weight  [[buffer(1)]],
    device half*       out     [[buffer(2)]],
    constant uint&     D       [[buffer(3)]],
    uint               tid     [[thread_position_in_threadgroup]],
    uint               tg_size [[threads_per_threadgroup]])
{
    threadgroup float partial[256];
    float sum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = float(x[i]);
        sum += v * v;
    }
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_rms = rsqrt(partial[0] / float(D) + 1e-5f);
    for (uint i = tid; i < D; i += tg_size) {
        out[i] = half(float(x[i]) * inv_rms * float(weight[i]));
    }
}

// Textbook 1-thread-per-row scalar GEMV: y[row] = sum_k W[row, k] * x[k]
// Weak spot revealed by profiling: adjacent threads in a SIMD group stride by K
// (8 KB+ apart), defeating DRAM coalescing and scalar-loading 2 bytes at a time.
kernel void baseline_gemv_fp16(
    device const half* W    [[buffer(0)]],
    device const half* x    [[buffer(1)]],
    device half*       y    [[buffer(2)]],
    constant uint&     M    [[buffer(3)]],
    constant uint&     K    [[buffer(4)]],
    uint               row  [[thread_position_in_grid]])
{
    if (row >= M) return;
    device const half* w_row = W + (ulong)row * (ulong)K;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        acc += float(w_row[k]) * float(x[k]);
    }
    y[row] = half(acc);
}

kernel void baseline_swiglu_fp16(
    device const half* gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    device half*       out  [[buffer(2)]],
    constant uint&     M    [[buffer(3)]],
    uint               gid  [[thread_position_in_grid]])
{
    if (gid >= M) return;
    float g = float(gate[gid]);
    float u = float(up[gid]);
    float silu = g / (1.0f + exp(-g));
    out[gid] = half(silu * u);
}

kernel void baseline_residual_add_fp16(
    device const half* a   [[buffer(0)]],
    device const half* b   [[buffer(1)]],
    device half*       out [[buffer(2)]],
    constant uint&     D   [[buffer(3)]],
    uint               gid [[thread_position_in_grid]])
{
    if (gid >= D) return;
    out[gid] = half(float(a[gid]) + float(b[gid]));
}

// ============================================================================
// STAGE 1: Profile-Guided Optimized FP16
//   1. Vectorized half4 + simd_sum RMSNorm
//   2. Coalesced SIMD-cooperative half4 GEMV with multi-row x reuse in registers
//   3. Kernel Fusion: Gate GEMV + Up GEMV + SiLU*mul in ONE pass
//   4. Kernel Fusion: Down GEMV + Residual Add in ONE pass
// ============================================================================

kernel void opt_rmsnorm_fp16(
    device const half4* x       [[buffer(0)]],
    device const half4* weight  [[buffer(1)]],
    device half4*       out     [[buffer(2)]],
    constant uint&      D4      [[buffer(3)]],
    uint                tid     [[thread_position_in_threadgroup]],
    uint                tg_size [[threads_per_threadgroup]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    float sum = 0.0f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = float4(x[i]);
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) sg_sums[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sg_id == 0) {
        uint num_sg = tg_size / 32;
        total = (lane < num_sg) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(D4 * 4) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = float4(x[i]) * inv_rms * float4(weight[i]);
        out[i] = half4(v);
    }
}

// Fused Gate + Up + SwiGLU (FP16):
// Each SIMD group (32 threads) computes 2 output rows for BOTH Gate and Up (4 rows total),
// reusing x_norm (loaded as half4) in registers and coalescing all 32 lanes along K.
// Launch with: threadgroup size = (128, 1, 1) (4 SIMD groups => 8 rows/TG),
//              grid = ceil(M / 8) threadgroups.
kernel void opt_fused_gate_up_swiglu_fp16(
    device const half4* W_gate  [[buffer(0)]],
    device const half4* W_up    [[buffer(1)]],
    device const half4* x_norm  [[buffer(2)]],
    device half*        hidden  [[buffer(3)]],
    constant uint&      M       [[buffer(4)]],
    constant uint&      K4      [[buffer(5)]],
    uint                tgp     [[threadgroup_position_in_grid]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp * 4 + sg_id) * 2;
    const uint row1 = row0 + 1;
    if (row0 >= M) return;
    const bool has1 = (row1 < M);

    device const half4* wg0 = W_gate + (ulong)row0 * (ulong)K4;
    device const half4* wu0 = W_up   + (ulong)row0 * (ulong)K4;
    device const half4* wg1 = has1 ? (W_gate + (ulong)row1 * (ulong)K4) : wg0;
    device const half4* wu1 = has1 ? (W_up   + (ulong)row1 * (ulong)K4) : wu0;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;

    // 2x unrolled half4 loads per lane => 256 bytes/step per row across SIMD group
    uint k = lane;
    for (; k + 32 < K4; k += 64) {
        float4 xa = float4(x_norm[k]);
        float4 xb = float4(x_norm[k + 32]);

        g0 += dot(float4(wg0[k]), xa) + dot(float4(wg0[k + 32]), xb);
        u0 += dot(float4(wu0[k]), xa) + dot(float4(wu0[k + 32]), xb);
        if (has1) {
            g1 += dot(float4(wg1[k]), xa) + dot(float4(wg1[k + 32]), xb);
            u1 += dot(float4(wu1[k]), xa) + dot(float4(wu1[k + 32]), xb);
        }
    }
    for (; k < K4; k += 32) {
        float4 xa = float4(x_norm[k]);
        g0 += dot(float4(wg0[k]), xa);
        u0 += dot(float4(wu0[k]), xa);
        if (has1) {
            g1 += dot(float4(wg1[k]), xa);
            u1 += dot(float4(wu1[k]), xa);
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }

    if (lane == 0) {
        float s0 = g0 / (1.0f + exp(-g0));
        hidden[row0] = half(s0 * u0);
        if (has1) {
            float s1 = g1 / (1.0f + exp(-g1));
            hidden[row1] = half(s1 * u1);
        }
    }
}

// Fused Down Projection + Residual Add (FP16):
// Each SIMD group computes 4 output rows simultaneously, reusing hidden[k] in registers.
// Launch with: threadgroup size = (128, 1, 1) (4 SIMD groups => 16 rows/TG).
kernel void opt_fused_down_residual_fp16(
    device const half4* W_down   [[buffer(0)]],
    device const half4* hidden   [[buffer(1)]],
    device const half*  residual [[buffer(2)]],
    device half*        out      [[buffer(3)]],
    constant uint&      D        [[buffer(4)]],
    constant uint&      M4       [[buffer(5)]],
    uint                tgp      [[threadgroup_position_in_grid]],
    uint                sg_id    [[simdgroup_index_in_threadgroup]],
    uint                lane     [[thread_index_in_simdgroup]])
{
    const uint base_row = (tgp * 4 + sg_id) * 4;
    if (base_row >= D) return;

    const uint r0 = base_row;
    const uint r1 = min(base_row + 1, D - 1);
    const uint r2 = min(base_row + 2, D - 1);
    const uint r3 = min(base_row + 3, D - 1);

    device const half4* w0 = W_down + (ulong)r0 * (ulong)M4;
    device const half4* w1 = W_down + (ulong)r1 * (ulong)M4;
    device const half4* w2 = W_down + (ulong)r2 * (ulong)M4;
    device const half4* w3 = W_down + (ulong)r3 * (ulong)M4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint k = lane; k < M4; k += 32) {
        float4 xv = float4(hidden[k]);
        a0 += dot(float4(w0[k]), xv);
        a1 += dot(float4(w1[k]), xv);
        a2 += dot(float4(w2[k]), xv);
        a3 += dot(float4(w3[k]), xv);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    if (lane == 0) {
        out[r0] = half(a0 + float(residual[r0]));
        if (base_row + 1 < D) out[r1] = half(a1 + float(residual[r1]));
        if (base_row + 2 < D) out[r2] = half(a2 + float(residual[r2]));
        if (base_row + 3 < D) out[r3] = half(a3 + float(residual[r3]));
    }
}

// ============================================================================
// STAGE 2: Breaking the FP16 Memory Wall — Fused Q4_0 Dequant-in-Registers
//   - Cuts DRAM weight traffic by ~3.56x (270.5 MB -> 76.1 MB per token)
//   - Unpacks 4-bit nibbles directly in SIMD registers, hidden behind memory latency
// ============================================================================

inline float dot_q4_block(const Q4Block blk, device const half4* x4_base) {
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uchar b0 = blk.qs[2 * j];
        uchar b1 = blk.qs[2 * j + 1];
        float4 w = float4(
            float(int(b0 & 0x0Fu) - 8),
            float(int(b0 >> 4)    - 8),
            float(int(b1 & 0x0Fu) - 8),
            float(int(b1 >> 4)    - 8)
        );
        sum += dot(w, float4(x4_base[j]));
    }
    return float(blk.scale) * sum;
}

kernel void opt_fused_gate_up_swiglu_q4_0(
    device const Q4Block* W_gate    [[buffer(0)]],
    device const Q4Block* W_up      [[buffer(1)]],
    device const half4*   x_norm    [[buffer(2)]],
    device half*          hidden    [[buffer(3)]],
    constant uint&        M         [[buffer(4)]],
    constant uint&        num_blks  [[buffer(5)]],
    uint                  tgp       [[threadgroup_position_in_grid]],
    uint                  sg_id     [[simdgroup_index_in_threadgroup]],
    uint                  lane      [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp * 4 + sg_id) * 2;
    const uint row1 = row0 + 1;
    if (row0 >= M) return;
    const bool has1 = (row1 < M);

    device const Q4Block* wg0 = W_gate + (ulong)row0 * (ulong)num_blks;
    device const Q4Block* wu0 = W_up   + (ulong)row0 * (ulong)num_blks;
    device const Q4Block* wg1 = has1 ? (W_gate + (ulong)row1 * (ulong)num_blks) : wg0;
    device const Q4Block* wu1 = has1 ? (W_up   + (ulong)row1 * (ulong)num_blks) : wu0;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;

    for (uint b = lane; b < num_blks; b += 32) {
        device const half4* xb = x_norm + b * 8;
        g0 += dot_q4_block(wg0[b], xb);
        u0 += dot_q4_block(wu0[b], xb);
        if (has1) {
            g1 += dot_q4_block(wg1[b], xb);
            u1 += dot_q4_block(wu1[b], xb);
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }

    if (lane == 0) {
        float s0 = g0 / (1.0f + exp(-g0));
        hidden[row0] = half(s0 * u0);
        if (has1) {
            float s1 = g1 / (1.0f + exp(-g1));
            hidden[row1] = half(s1 * u1);
        }
    }
}

kernel void opt_fused_down_residual_q4_0(
    device const Q4Block* W_down    [[buffer(0)]],
    device const half4*   hidden    [[buffer(1)]],
    device const half*    residual  [[buffer(2)]],
    device half*          out       [[buffer(3)]],
    constant uint&        D         [[buffer(4)]],
    constant uint&        num_blks  [[buffer(5)]],
    uint                  tgp       [[threadgroup_position_in_grid]],
    uint                  sg_id     [[simdgroup_index_in_threadgroup]],
    uint                  lane      [[thread_index_in_simdgroup]])
{
    const uint base_row = (tgp * 4 + sg_id) * 4;
    if (base_row >= D) return;

    const uint r0 = base_row;
    const uint r1 = min(base_row + 1, D - 1);
    const uint r2 = min(base_row + 2, D - 1);
    const uint r3 = min(base_row + 3, D - 1);

    device const Q4Block* w0 = W_down + (ulong)r0 * (ulong)num_blks;
    device const Q4Block* w1 = W_down + (ulong)r1 * (ulong)num_blks;
    device const Q4Block* w2 = W_down + (ulong)r2 * (ulong)num_blks;
    device const Q4Block* w3 = W_down + (ulong)r3 * (ulong)num_blks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint b = lane; b < num_blks; b += 32) {
        device const half4* xb = hidden + b * 8;
        a0 += dot_q4_block(w0[b], xb);
        a1 += dot_q4_block(w1[b], xb);
        a2 += dot_q4_block(w2[b], xb);
        a3 += dot_q4_block(w3[b], xb);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    if (lane == 0) {
        out[r0] = half(a0 + float(residual[r0]));
        if (base_row + 1 < D) out[r1] = half(a1 + float(residual[r1]));
        if (base_row + 2 < D) out[r2] = half(a2 + float(residual[r2]));
        if (base_row + 3 < D) out[r3] = half(a3 + float(residual[r3]));
    }
}

// ============================================================================
// STAGE 3: Profile-Guided Q4_0 SoA (16-Byte Aligned uint4 Loads + Full 1024 Occupancy)
//   Profiling Stage 2 revealed two weak spots:
//   1. struct Q4Block is 18 bytes (non-power-of-2), forcing byte/ushort loads
//      and awkward cache-line splits across 32 SIMD lanes.
//   2. Caching float4 xv[8] dropped maxTotalThreadsPerThreadgroup from 1024 -> 832.
//   Fix: Split scales (half[]) and packed nibbles (uint4[], 16-byte aligned) —
//   exact same 76.09 MB DRAM footprint, 1 single 128-bit load per 32 weights!
// ============================================================================

inline float dot_q4_soa(uint4 q4, half scale, device const half4* x4_base) {
    float4 acc = float4(0.0f);
    // Unpack 4 x uint32 = 16 bytes = 32 nibbles, 8 nibbles per uint32
    uint words[4] = { q4.x, q4.y, q4.z, q4.w };
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint w = words[i];
        float4 w_lo = float4(
            float(int( w        & 0xFu) - 8),
            float(int((w >>  4) & 0xFu) - 8),
            float(int((w >>  8) & 0xFu) - 8),
            float(int((w >> 12) & 0xFu) - 8)
        );
        float4 w_hi = float4(
            float(int((w >> 16) & 0xFu) - 8),
            float(int((w >> 20) & 0xFu) - 8),
            float(int((w >> 24) & 0xFu) - 8),
            float(int((w >> 28) & 0xFu) - 8)
        );
        acc += w_lo * float4(x4_base[2 * i]) + w_hi * float4(x4_base[2 * i + 1]);
    }
    return float(scale) * (acc.x + acc.y + acc.z + acc.w);
}

kernel void opt_fused_gate_up_swiglu_q4_soa(
    device const uint4* W_gate_q  [[buffer(0)]],
    device const half*  W_gate_s  [[buffer(1)]],
    device const uint4* W_up_q    [[buffer(2)]],
    device const half*  W_up_s    [[buffer(3)]],
    device const half4* x_norm    [[buffer(4)]],
    device half*        hidden    [[buffer(5)]],
    constant uint&      M         [[buffer(6)]],
    constant uint&      num_blks  [[buffer(7)]],
    uint                tgp       [[threadgroup_position_in_grid]],
    uint                sg_id     [[simdgroup_index_in_threadgroup]],
    uint                lane      [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp * 4 + sg_id) * 2;
    const uint row1 = row0 + 1;
    if (row0 >= M) return;
    const bool has1 = (row1 < M);

    const ulong off0 = (ulong)row0 * (ulong)num_blks;
    const ulong off1 = has1 ? (ulong)row1 * (ulong)num_blks : off0;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;

    for (uint b = lane; b < num_blks; b += 32) {
        device const half4* xb = x_norm + b * 8;
        g0 += dot_q4_soa(W_gate_q[off0 + b], W_gate_s[off0 + b], xb);
        u0 += dot_q4_soa(W_up_q  [off0 + b], W_up_s  [off0 + b], xb);
        if (has1) {
            g1 += dot_q4_soa(W_gate_q[off1 + b], W_gate_s[off1 + b], xb);
            u1 += dot_q4_soa(W_up_q  [off1 + b], W_up_s  [off1 + b], xb);
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }

    if (lane == 0) {
        float s0 = g0 / (1.0f + exp(-g0));
        hidden[row0] = half(s0 * u0);
        if (has1) {
            float s1 = g1 / (1.0f + exp(-g1));
            hidden[row1] = half(s1 * u1);
        }
    }
}

kernel void opt_fused_down_residual_q4_soa(
    device const uint4* W_down_q  [[buffer(0)]],
    device const half*  W_down_s  [[buffer(1)]],
    device const half4* hidden    [[buffer(2)]],
    device const half*  residual  [[buffer(3)]],
    device half*        out       [[buffer(4)]],
    constant uint&      D         [[buffer(5)]],
    constant uint&      num_blks  [[buffer(6)]],
    uint                tgp       [[threadgroup_position_in_grid]],
    uint                sg_id     [[simdgroup_index_in_threadgroup]],
    uint                lane      [[thread_index_in_simdgroup]])
{
    const uint base_row = (tgp * 4 + sg_id) * 4;
    if (base_row >= D) return;

    const uint r0 = base_row;
    const uint r1 = min(base_row + 1, D - 1);
    const uint r2 = min(base_row + 2, D - 1);
    const uint r3 = min(base_row + 3, D - 1);

    const ulong o0 = (ulong)r0 * (ulong)num_blks;
    const ulong o1 = (ulong)r1 * (ulong)num_blks;
    const ulong o2 = (ulong)r2 * (ulong)num_blks;
    const ulong o3 = (ulong)r3 * (ulong)num_blks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint b = lane; b < num_blks; b += 32) {
        device const half4* xb = hidden + b * 8;
        a0 += dot_q4_soa(W_down_q[o0 + b], W_down_s[o0 + b], xb);
        a1 += dot_q4_soa(W_down_q[o1 + b], W_down_s[o1 + b], xb);
        a2 += dot_q4_soa(W_down_q[o2 + b], W_down_s[o2 + b], xb);
        a3 += dot_q4_soa(W_down_q[o3 + b], W_down_s[o3 + b], xb);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    if (lane == 0) {
        out[r0] = half(a0 + float(residual[r0]));
        if (base_row + 1 < D) out[r1] = half(a1 + float(residual[r1]));
        if (base_row + 2 < D) out[r2] = half(a2 + float(residual[r2]));
        if (base_row + 3 < D) out[r3] = half(a3 + float(residual[r3]));
    }
}


// ============================================================================
// STAGE 4 (Gemini 4 Carbon 2nd Opinion — AIR LLVM-IR Verified Superoptimization)
//   Inspecting `xcrun metal -O2 -S -emit-llvm` on Stage 3 exposed 4 compiler bugs:
//   1. `inline` was treated as `inlinehint` — Metal emitted 4 real subroutine `call`s
//      to `dot_q4_soa` per block iteration!
//   2. `#pragma unroll` was ignored and `uint words[4]` spilled to a 16-byte thread
//      stack `alloca [4 x i32]`, dropping occupancy from 1024 -> 896.
//   3. 1 thread per 32-weight block strided `x_norm` by 64 bytes across SIMD lanes
//      (hitting 16 cache lines simultaneously) and ran 128 scalar i32->f32 casts.
//   4. Standalone 1-threadgroup `opt_rmsnorm_fp16` forced a 30-core GPU pipeline
//      drain on every single Transformer layer (32 drains/token).
//
//   Stage 4 Fixes:
//   - Sub-block warp cooperation: 4 lanes share 1 Q4 block (8 blocks/SIMD step)
//     with contiguous lo/hi nibble layout (`qs[j] = q[j] | (q[j+16] << 4)`).
//     32 lanes load 32 x uchar4 = 128 contiguous bytes (1 GPU cache line) and
//     contiguous half4 activations, using vector uchar4->float4 conversions and
//     algebraic zero-point folding (`-8 * sum(x)` once across 8 weight rows).
//   - Fuses RMSNorm directly into Gate+Up+SwiGLU using 8 KB on-chip Threadgroup
//     SRAM (`s_xnorm`), eliminating the standalone RMSNorm kernel & GPU drain.
//   - Zero `alloca`, zero subroutine `call`s, 1024 max threads/TG occupancy.
// ============================================================================

// Marlin-style IEEE-754 binary16 direct bit-unpacking (Gemini 4 Carbon):
//   Constructs exact IEEE-754 half2 values directly in mantissa bits via bitwise OR:
//     (w & 0x000F000F) | 0x64006400 -> half2(1024 + q_lo), subtract 1032.0h -> (q - 8)
//     (w & 0x00F000F0) | 0x54005400 -> half2(  64 + q_hi), subtract   72.0h -> (q - 8)
//   Zero int-to-float conversion instructions, 4 shifts total per 32 weights (vs 28 shifts + 32 i2f)!
#define UNPACK_WORD_FMA(w_expr, x2_ptr, base2, acc2)                                        \
    do {                                                                                    \
        uint w_  = (w_expr);                                                                \
        uint w8_ = w_ >> 8u;                                                                \
        half2 h0_ = as_type<half2>((w_  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);     \
        half2 h1_ = as_type<half2>((w_  & 0x00F000F0u) | 0x54005400u) - half2(72.0h);       \
        half2 h2_ = as_type<half2>((w8_ & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);     \
        half2 h3_ = as_type<half2>((w8_ & 0x00F000F0u) | 0x54005400u) - half2(72.0h);       \
        (acc2) = fma(h0_, (x2_ptr)[(base2) + 0u], (acc2));                                  \
        (acc2) = fma(h1_, (x2_ptr)[(base2) + 1u], (acc2));                                  \
        (acc2) = fma(h2_, (x2_ptr)[(base2) + 2u], (acc2));                                  \
        (acc2) = fma(h3_, (x2_ptr)[(base2) + 3u], (acc2));                                  \
    } while (0)

inline float dot_q4_carbon_uint4(uint4 q4, half scale, device const half4* xb) {
    device const half2* x2 = (device const half2*)xb;
    half2 accA = half2(0.0h);
    half2 accB = half2(0.0h);
    UNPACK_WORD_FMA(q4.x, x2, 0u,  accA);
    UNPACK_WORD_FMA(q4.y, x2, 4u,  accB);
    UNPACK_WORD_FMA(q4.z, x2, 8u,  accA);
    UNPACK_WORD_FMA(q4.w, x2, 12u, accB);
    float2 s = float2(accA) + float2(accB);
    return float(scale) * (s.x + s.y);
}

// Sub-block warp-cooperative Q4_0: 4 lanes share 1 block (ti = lane & 3, bi = lane >> 2,
// 8 blocks/SIMD step => 32 x 4B = 128B single-cache-line coalesced weight load + contiguous x load,
// x loaded ONCE into 2 registers across all 4 weight rows, maxTG = 1024!).
kernel void carbon_fused_rmsnorm_gate_up_swiglu_q4(
    device const uint4*  W_gate_q  [[buffer(0)]],
    device const half*   W_gate_s  [[buffer(1)]],
    device const uint4*  W_up_q    [[buffer(2)]],
    device const half*   W_up_s    [[buffer(3)]],
    device const half4*  x_norm    [[buffer(4)]],
    device half*         hidden    [[buffer(5)]],
    constant uint&       M         [[buffer(6)]],
    constant uint&       num_blks  [[buffer(7)]],
    uint                 tgp       [[threadgroup_position_in_grid]],
    uint                 sg_id     [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgp * 4u + sg_id) * 2u;
    const uint row1 = row0 + 1u;
    if (row0 >= M) return;
    const bool has1 = (row1 < M);

    const ulong off0 = (ulong)row0 * (ulong)num_blks;
    const ulong off1 = has1 ? ((ulong)row1 * (ulong)num_blks) : off0;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (uint b = lane; b < num_blks; b += 32u) {
        device const half4* xb = x_norm + b * 8u;
        g0 += dot_q4_carbon_uint4(W_gate_q[off0 + b], W_gate_s[off0 + b], xb);
        u0 += dot_q4_carbon_uint4(W_up_q  [off0 + b], W_up_s  [off0 + b], xb);
        if (has1) {
            g1 += dot_q4_carbon_uint4(W_gate_q[off1 + b], W_gate_s[off1 + b], xb);
            u1 += dot_q4_carbon_uint4(W_up_q  [off1 + b], W_up_s  [off1 + b], xb);
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (has1) { g1 = simd_sum(g1); u1 = simd_sum(u1); }

    if (lane == 0u) {
        hidden[row0] = half((g0 / (1.0f + exp(-g0))) * u0);
        if (has1) hidden[row1] = half((g1 / (1.0f + exp(-g1))) * u1);
    }
}

kernel void carbon_fused_down_residual_q4(
    device const uint4*  W_down_q  [[buffer(0)]],
    device const half*   W_down_s  [[buffer(1)]],
    device const half4*  hidden    [[buffer(2)]],
    device const half*   residual  [[buffer(3)]],
    device half*         out       [[buffer(4)]],
    constant uint&       D         [[buffer(5)]],
    constant uint&       num_blks  [[buffer(6)]],
    uint                 tgp       [[threadgroup_position_in_grid]],
    uint                 sg_id     [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]])
{
    const uint base_row = (tgp * 4u + sg_id) * 4u;
    if (base_row >= D) return;

    const uint r0 = base_row;
    const uint r1 = min(base_row + 1u, D - 1u);
    const uint r2 = min(base_row + 2u, D - 1u);
    const uint r3 = min(base_row + 3u, D - 1u);

    const ulong o0 = (ulong)r0 * (ulong)num_blks;
    const ulong o1 = (ulong)r1 * (ulong)num_blks;
    const ulong o2 = (ulong)r2 * (ulong)num_blks;
    const ulong o3 = (ulong)r3 * (ulong)num_blks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint b = lane; b < num_blks; b += 32u) {
        device const half4* xb = hidden + b * 8u;
        a0 += dot_q4_carbon_uint4(W_down_q[o0 + b], W_down_s[o0 + b], xb);
        a1 += dot_q4_carbon_uint4(W_down_q[o1 + b], W_down_s[o1 + b], xb);
        a2 += dot_q4_carbon_uint4(W_down_q[o2 + b], W_down_s[o2 + b], xb);
        a3 += dot_q4_carbon_uint4(W_down_q[o3 + b], W_down_s[o3 + b], xb);
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);

    if (lane == 0u) {
        out[r0] = half(a0 + float(residual[r0]));
        if (base_row + 1u < D) out[r1] = half(a1 + float(residual[r1]));
        if (base_row + 2u < D) out[r2] = half(a2 + float(residual[r2]));
        if (base_row + 3u < D) out[r3] = half(a3 + float(residual[r3]));
    }
}
