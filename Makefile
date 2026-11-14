CXX      = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Wextra -Icommon

HEADERS = $(wildcard common/*.h)

.PHONY: cpu test clean

cpu: bin/cpu_omp

bin:
	mkdir -p bin

bin/cpu_omp: cpu/attention_omp.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< -o $@

test: cpu
	./bin/cpu_omp --demo
	./bin/cpu_omp --L 256 --d 32 --reps 2
	./bin/cpu_omp --L 4096 --d 64 --reps 1 --check-rows 16

clean:
	rm -rf bin build
