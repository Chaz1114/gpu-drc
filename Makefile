GPU_ARCH ?= sm_90a
NVCC := nvcc
NVCC_BASE_FLAGS := -arch=$(GPU_ARCH) -std=c++17 -O3 -use_fast_math \
                   --threads 0 \
                   -maxrregcount=128 \
                   -lineinfo \
                   -I$(CURDIR)/include

NVCC_HOPPER_FLAGS := -Xptxas -dlcm=cg
NVCC_FLAGS := $(NVCC_BASE_FLAGS) $(if $(filter sm_90a sm_90,$(GPU_ARCH)),$(NVCC_HOPPER_FLAGS),)

LDFLAGS := -lcuda -lcudart -lcurand

SRC_DIR := src
KERNEL_DIR := kernels
OBJ_DIR := build
TARGET := libgpudrc.a
TEST_TARGET := gpu_drc_test

KERNEL_SRCS := $(wildcard $(KERNEL_DIR)/*.cu)
HOST_SRCS := $(wildcard $(SRC_DIR)/*.cpp)

KERNEL_OBJS := $(patsubst $(KERNEL_DIR)/%.cu,$(OBJ_DIR)/%.o,$(KERNEL_SRCS))
HOST_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(HOST_SRCS))

ALL_OBJS := $(KERNEL_OBJS) $(HOST_OBJS)

.PHONY: all clean test sm_analysis profile

all: $(OBJ_DIR) $(TARGET) $(TEST_TARGET)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/%.o: $(KERNEL_DIR)/%.cu
	$(NVCC) $(NVCC_FLAGS) -dc -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(TARGET): $(ALL_OBJS)
	ar rcs $@ $^

$(TEST_TARGET): test/test_main.cpp $(TARGET)
	$(NVCC) $(NVCC_FLAGS) -o $@ test/test_main.cpp -L. -lgpudrc $(LDFLAGS)

sm_analysis:
	$(NVCC) $(NVCC_FLAGS) --ptxas-options=-v -dc $(KERNEL_DIR)/drc_edge_check.cu -o /dev/null

profile:
	ncu --set full --target-processes all ./$(TEST_TARGET)

clean:
	rm -rf $(OBJ_DIR) $(TARGET) $(TEST_TARGET)
