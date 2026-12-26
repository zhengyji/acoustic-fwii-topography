# C++17 and OpenMP. Use "make mpi" for a fresh Open MPI build.
CXX ?= g++
MPICXX ?= mpic++
FLAGS = -O3 -std=c++17 -fopenmp -fno-fast-math -ffp-contract=off
.PHONY: all serial mpi
all: serial

serial:
	mkdir -p build
	$(CXX) $(FLAGS) -DFWII_NO_MPI topopml5/normal_cpml.cpp -o build/canadian5_normal_cpml
	$(CXX) $(FLAGS) -DFWII_NO_MPI topopml5/check_state_transpose.cpp -o build/canadian5_check_state_transpose
	echo serial > build/mode

mpi:
	mkdir -p build
	$(MPICXX) $(FLAGS) topopml5/normal_cpml.cpp -o build/canadian5_normal_cpml
	$(MPICXX) $(FLAGS) topopml5/check_state_transpose.cpp -o build/canadian5_check_state_transpose
	echo mpi > build/mode
