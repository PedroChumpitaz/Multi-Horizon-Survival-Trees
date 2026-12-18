CXX := nvcc
CXXFLAGS := -O3 -std=c++17 -Iinclude -arch=sm_86 -lineinfo

SRCS := src/main.cpp src/host.cpp src/subtree_search.cu src/nested_search.cu src/survival_partition.cpp
HDRS := include/solver.h include/types.h include/leaf_statistics.cuh

TARGET := build/survtree

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -rf build


build/fixed_size: src/fixed_size.cpp
	mkdir -p build
	g++ -O3 -std=c++17 src/fixed_size.cpp -o build/fixed_size
