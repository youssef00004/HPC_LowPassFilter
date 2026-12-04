@echo off
REM Build on Windows with MSYS2 UCRT64 g++ (C:\msys64\ucrt64\bin on PATH)
REM and the MS-MPI headers/import library from: pacman -S mingw-w64-ucrt-x86_64-msmpi
REM The MS-MPI runtime (mpiexec) must be installed separately (msmpisetup.exe).
cd /d "%~dp0.."
if not exist bin mkdir bin
set CXXFLAGS=-O2 -std=c++17 -Wall -Iinclude
g++ %CXXFLAGS% src\lpf_seq.cpp -o bin\lpf_seq.exe || exit /b 1
g++ %CXXFLAGS% -fopenmp src\lpf_omp.cpp -o bin\lpf_omp.exe || exit /b 1
g++ %CXXFLAGS% src\lpf_mpi.cpp -o bin\lpf_mpi.exe -lmsmpi || exit /b 1
echo Built: bin\lpf_seq.exe bin\lpf_omp.exe bin\lpf_mpi.exe
