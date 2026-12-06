#!/usr/bin/env bash
# Build all three versions with the same optimisation level (-O2).
# Linux (OpenMPI/MPICH) or Windows MSYS2 UCRT64 (g++ + mingw-w64-ucrt-x86_64-msmpi).
set -e
cd "$(dirname "$0")/.."
mkdir -p bin
CXXFLAGS="-O2 -std=c++17 -Wall -Iinclude"
g++    $CXXFLAGS src/lpf_seq.cpp -o bin/lpf_seq
g++    $CXXFLAGS -fopenmp src/lpf_omp.cpp -o bin/lpf_omp
# On MSYS2, mpicxx wraps g++ and links MS-MPI (libmsmpi).
mpicxx $CXXFLAGS src/lpf_mpi.cpp -o bin/lpf_mpi
echo "Built: bin/lpf_seq bin/lpf_omp bin/lpf_mpi"
