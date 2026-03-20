NVCC       = nvcc
ARCH      ?= sm_70
NVCC_FLAGS = -O3 -arch=$(ARCH) --use_fast_math -lineinfo

# GPU targets:
#   V100:  make ARCH=sm_70
#   T4:    make ARCH=sm_75
#   A100:  make ARCH=sm_80
#   H100:  make ARCH=sm_90

all: dreidel_hash dreidel_v2 dreidel_v3 dreidel_v5

dreidel_hash: dreidel_hash.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

dreidel_v2: dreidel_v2.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

dreidel_v3: dreidel_v3.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

dreidel_v5: dreidel_v5.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

# Generate test vectors from Python reference
vectors:
	cd .. && python generate_test_vectors.py

# Verify all versions
verify: all vectors
	./dreidel_hash --verify
	./dreidel_v2 --verify
	./dreidel_v3 --verify

# Benchmark all versions
bench: all
	@echo "============================================================"
	@echo "  v1 (multiplicative charging, 2.5 ops/byte)"
	@echo "============================================================"
	./dreidel_hash
	@echo ""
	@echo "============================================================"
	@echo "  v2 (modular inverse, 8.1 ops/byte)"
	@echo "============================================================"
	./dreidel_v2
	@echo ""
	@echo "============================================================"
	@echo "  v3 (squaring, 0.75 ops/byte)"
	@echo "============================================================"
	./dreidel_v3

clean:
	rm -f dreidel_hash dreidel_v2 dreidel_v3 dreidel_v5
	rm -f test_vectors*.bin

.PHONY: all vectors verify bench clean
