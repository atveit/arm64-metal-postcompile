BUILD_DIR = build
PROFILE_DIR = profiles

.PHONY: all bench inspect trace test clean

all: $(BUILD_DIR)/bench $(BUILD_DIR)/llm_kernels.metallib

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# 1. Compile Metal shaders -> AIR (LLVM bitcode) -> metallib
$(BUILD_DIR)/llm_kernels.air: shaders/llm_kernels.metal | $(BUILD_DIR)
	xcrun -sdk macosx metal -O2 -c $< -o $@

$(BUILD_DIR)/llm_kernels.metallib: $(BUILD_DIR)/llm_kernels.air
	xcrun -sdk macosx metallib $< -o $@

# 2. Assemble hand-written ARM64 NEON assembly
$(BUILD_DIR)/neon_kernels.o: asm/neon_kernels.s | $(BUILD_DIR)
	clang -arch arm64 -c $< -o $@

# 3. Compile Swift + link ARM64 NEON assembly
$(BUILD_DIR)/bench: src/main.swift src/RawMachineCode.swift $(BUILD_DIR)/neon_kernels.o | $(BUILD_DIR)
	swiftc -O -framework Metal -framework Foundation \
		src/main.swift src/RawMachineCode.swift $(BUILD_DIR)/neon_kernels.o \
		-o $@

# 4. Run full verified GPU + CPU benchmark suite
bench: all
	./$(BUILD_DIR)/bench

# 5. Post-compile output inspection: emit Swift ARM64 assembly + disassemble binary + AIR stats
inspect: all
	swiftc -O -whole-module-optimization -emit-assembly -framework Metal -framework Foundation \
		src/main.swift src/RawMachineCode.swift -o $(BUILD_DIR)/swift_emitted.s
	otool -tV $(BUILD_DIR)/neon_kernels.o > $(BUILD_DIR)/neon_kernels.disasm.txt
	xcrun -sdk macosx metal-objdump -d $(BUILD_DIR)/llm_kernels.air > $(BUILD_DIR)/llm_kernels.air.txt 2>&1 || \
		xcrun -sdk macosx metal-nm $(BUILD_DIR)/llm_kernels.air > $(BUILD_DIR)/llm_kernels.air.txt 2>&1 || true
	@echo "Emitted: $(BUILD_DIR)/swift_emitted.s, $(BUILD_DIR)/neon_kernels.disasm.txt, $(BUILD_DIR)/llm_kernels.air.txt"

# 6. Hardware profiling via Apple Instruments CLI (xcrun xctrace)
trace: all
	mkdir -p $(PROFILE_DIR)
	rm -rf $(PROFILE_DIR)/gpu_opt_fp16.trace $(PROFILE_DIR)/cpu_time.trace
	xcrun xctrace record --template "Metal System Trace" --output $(PROFILE_DIR)/gpu_opt_fp16.trace \
		--launch -- ./$(BUILD_DIR)/bench --profile-gpu-opt-fp16
	xcrun xctrace record --template "Time Profiler" --output $(PROFILE_DIR)/cpu_time.trace \
		--launch -- ./$(BUILD_DIR)/bench --profile-cpu

test: all
	pytest -v

clean:
	rm -rf $(BUILD_DIR) $(PROFILE_DIR)/*.trace
