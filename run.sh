#!/bin/bash
#SBATCH --job-name=mpi_matmul
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --time=00:10:00
#SBATCH --output=mpi_result_%j.txt

module load mpi/openmpi-x86_64
mpirun -np 8 ./matMulMPI 2000