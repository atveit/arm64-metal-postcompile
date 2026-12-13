#!/usr/bin/env python3
"""
40-byte hand-encoded ARM64 (AArch64) machine code for iterative uint64_t fib(uint64_t n).
Zero compiler, zero assembler — maps 10 raw 32-bit opcodes directly into a macOS MAP_JIT
page and invokes them natively on Apple Silicon via ctypes.
"""

import ctypes
import platform
import struct

# 10 hand-encoded 32-bit AArch64 instructions (40 bytes)
FIB_OPCODES = (
    0xD2800001,  # movz x1, #0        (a = 0)
    0xD2800022,  # movz x2, #1        (b = 1)
    0xB40000C0,  # cbz  x0, +24       (if n == 0, jump to return)
    0x8B020023,  # add  x3, x1, x2    (next = a + b)
    0xAA0203E1,  # mov  x1, x2        (a = b)
    0xAA0303E2,  # mov  x2, x3        (b = next)
    0xD1000400,  # sub  x0, x0, #1    (n -= 1)
    0x17FFFFFB,  # b    -20           (loop)
    0xAA0103E0,  # mov  x0, x1        (return a)
    0xD65F03C0,  # ret
)


def make_raw_arm64_fib():
    assert platform.system() == "Darwin" and platform.machine() == "arm64", (
        f"Requires Apple Silicon macOS (got {platform.system()} {platform.machine()})"
    )

    code = struct.pack(f"<{len(FIB_OPCODES)}I", *FIB_OPCODES)
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
    ]
    libc.pthread_jit_write_protect_np.argtypes = [ctypes.c_int]
    libc.sys_icache_invalidate.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    PROT_RWX = 0x1 | 0x2 | 0x4
    MAP_PRIVATE_ANON_JIT = 0x0002 | 0x1000 | 0x0800  # MAP_PRIVATE | MAP_ANON | MAP_JIT

    buf = libc.mmap(None, 4096, PROT_RWX, MAP_PRIVATE_ANON_JIT, -1, 0)
    if not buf or buf == ctypes.c_void_p(-1).value:
        raise RuntimeError("mmap(MAP_JIT) failed")

    libc.pthread_jit_write_protect_np(0)  # writable
    ctypes.memmove(buf, code, len(code))
    libc.pthread_jit_write_protect_np(1)  # executable
    libc.sys_icache_invalidate(buf, len(code))

    fn = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_uint64)(buf)
    fn._jit_buf = buf  # keep reference alive
    return fn


if __name__ == "__main__":
    fib = make_raw_arm64_fib()
    print(f"Platform: {platform.machine()} {platform.platform()}")
    print(f"Raw machine code size: {len(FIB_OPCODES) * 4} bytes ({len(FIB_OPCODES)} opcodes)")
    for n in [0, 1, 2, 10, 20, 50, 90]:
        print(f"  fib({n:2d}) = {fib(n)}")
