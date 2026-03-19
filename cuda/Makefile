NVCC       = nvcc
ARCH      ?= sm_70
NVCC_FLAGS = -O3 -arch=$(ARCH) --use_fast_math -lineinfo

# For specific GPUs:
#   V100:  make ARCH=sm_70
#   A100:  make ARCH=sm_80
#   H100:  make ARCH=sm_90

all: dreidel_hash

dreidel_hash: dreidel_hash.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

# Generate test vectors from Python reference, then verify
verify: dreidel_hash test_vectors.bin
	./dreidel_hash --verify

test_vectors.bin:
	cd .. && python generate_test_vectors.py

bench: dreidel_hash
	./dreidel_hash

clean:
	rm -f dreidel_hash test_vectors.bin

.PHONY: all verify bench clean
