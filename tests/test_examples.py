import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))


def test_raw_arm64_fib_exact():
    from raw_arm64_fib import FIB_OPCODES, make_raw_arm64_fib

    assert len(FIB_OPCODES) == 10
    fib = make_raw_arm64_fib()

    expected = {
        0: 0,
        1: 1,
        2: 1,
        3: 2,
        10: 55,
        20: 6765,
        50: 12586269025,
        90: 2880067194370816120,
    }
    for n, val in expected.items():
        assert fib(n) == val, f"fib({n}) mismatch"


def test_swift_metal_neon_build_and_benchmark():
    # Clean build with zero warnings/errors
    res_build = subprocess.run(
        ["make", "clean", "all"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "warning:" not in res_build.stderr.lower(), f"Build warnings:\n{res_build.stderr}"

    # Run full verified GPU + CPU benchmark
    res = subprocess.run(
        ["./build/bench"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout

    # Verify Metal FP16 and Q4_0 accuracy against FP32 CPU oracle
    assert "Stage 0b: Baseline FP16 (1 CB)" in out
    assert "Stage 1:  Opt Fused FP16" in out
    assert "Stage 2:  Opt Fused Q4_0 (AoS)" in out
    assert "Stage 3:  Opt Fused Q4_0 (SoA)" in out
    assert "cos=1.000000" in out
    assert "cos=0.999" in out

    # Verify all 32-layer single-CB decode runs finished with finite activations
    finite_ok = re.findall(r"finite=OK", out)
    assert len(finite_ok) == 4, f"Expected 4 finite=OK 32L runs, got {len(finite_ok)}\n{out}"
    assert "finite=NAN" not in out

    # Verify GPU Stage 1 FP16 & Stage 4 Carbon Q4_0 achieved strong speedups over baseline
    m_speedup = re.search(
        r"Opt FP16 = ([0-9.]+)x\s+\|\s+Q4 AoS = ([0-9.]+)x\s+\|\s+Q4 SoA = ([0-9.]+)x\s+\|\s+Carbon Q4 = ([0-9.]+)x",
        out,
    )
    assert m_speedup is not None, f"Missing GPU speedup summary:\n{out}"
    assert float(m_speedup.group(1)) >= 4.0
    assert float(m_speedup.group(4)) >= 10.0

    # Verify CPU benchmark (including 88B and 160B Carbon raw ARM64 NEON MAP_JIT)
    assert "4. Raw ARM64 NEON machine code (88B JIT)" in out
    assert "7. Carbon Raw ARM64 NEON (160B MAP_JIT)" in out
    m_raw = re.search(
        r"7\. Carbon Raw ARM64 NEON \(160B MAP_JIT\)\s+\|\s+[0-9.]+ us \|\s+[0-9.]+ GB/s \|\s+([0-9.]+)x",
        out,
    )
    assert m_raw is not None, f"Missing raw ARM64 NEON CPU result:\n{out}"
    assert float(m_raw.group(1)) >= 5.0


def test_disassembly_inspection():
    subprocess.run(["make", "inspect"], cwd=ROOT, capture_output=True, text=True, check=True)
    swift_s = ROOT / "build" / "swift_emitted.s"
    neon_disasm = ROOT / "build" / "neon_kernels.disasm.txt"
    assert swift_s.exists() and swift_s.stat().st_size > 1000
    assert neon_disasm.exists() and "fmla.4s" in neon_disasm.read_text()
