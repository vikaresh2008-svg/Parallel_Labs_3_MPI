#include <mpi.h>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>

using namespace std;

void save_matrix(const double* mat, int n, const string& filename) {
    ofstream f(filename);
    if (!f.is_open()) return;
    f << n << "\n";
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) f << mat[i * n + j] << " ";
        f << "\n";
    }
    f.close();
}

void Flip(double *B, int Size) { 
    double temp = 0.0; 
    for (int i = 0; i < Size; i++) {
        for (int j = i + 1; j < Size; j++) {
            temp = B[i*Size+j];
            B[i*Size+j] = B[j*Size+i];
            B[j*Size+i] = temp;
        }
    }
}

void MatrixMultiplicationMPI(double *A, double *B, double *C, int Size, int ProcNum, int ProcRank) {
    int dim = Size;
    int ProcPartSize = dim / ProcNum; 
    int ProcPartElem = ProcPartSize * dim; 
    double* bufA = new double[ProcPartElem];
    double* bufB = new double[ProcPartElem];
    double* bufC = new double[ProcPartElem];
    int part = ProcPartSize * dim;

    if (ProcRank == 0) {
        Flip(B, Size); 
    }
    
    MPI_Scatter(A, part, MPI_DOUBLE, bufA, part, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatter(B, part, MPI_DOUBLE, bufB, part, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
    double temp = 0.0;
    for (int i = 0; i < ProcPartSize; i++) {
        for (int j = 0; j < ProcPartSize; j++) {
            for (int k = 0; k < dim; k++) 
                temp += bufA[i*dim+k] * bufB[j*dim+k];
            bufC[i*dim + j + ProcPartSize * ProcRank] = temp;
            temp = 0.0;
        }
    }

    int NextProc, PrevProc;
    MPI_Status Status;
    for (int p = 1; p < ProcNum; p++) {
        NextProc = (ProcRank + 1) % ProcNum;
        PrevProc = (ProcRank - 1 + ProcNum) % ProcNum;
        MPI_Sendrecv_replace(bufB, part, MPI_DOUBLE, NextProc, 0, PrevProc, 0, MPI_COMM_WORLD, &Status);
        
        temp = 0.0;
        for (int i = 0; i < ProcPartSize; i++) {
            for (int j = 0; j < ProcPartSize; j++) {
                for (int k = 0; k < dim; k++) {
                    temp += bufA[i*dim+k] * bufB[j*dim+k];
                }
                int ind = (ProcRank - p >= 0) ? (ProcRank - p) : (ProcNum - p + ProcRank);
                bufC[i*dim + j + ind * ProcPartSize] = temp;
                temp = 0.0;
            }
        }
    }
    
    MPI_Gather(bufC, ProcPartElem, MPI_DOUBLE, C, ProcPartElem, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    delete [] bufA;
    delete [] bufB;
    delete [] bufC;
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    
    int ProcNum, ProcRank;
    MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);
    MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);

    if (argc != 2) {
        if (ProcRank == 0) cout << "Usage: mpiexec -n <procs> " << argv[0] << " <N>" << endl;
        MPI_Finalize();
        return -1;
    }
    
    const int N = atoi(argv[1]);
    double *A = nullptr, *B = nullptr, *C = nullptr;
    
    if (ProcRank == 0) {
        A = new double[N*N];
        B = new double[N*N];
        C = new double[N*N];
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                A[i*N + j] = (i+1) * (j+1);
                B[i*N + j] = (i+1) + 2*(j+1);
            }
        }
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();
    
    MatrixMultiplicationMPI(A, B, C, N, ProcNum, ProcRank);
    
    double end_time = MPI_Wtime();
    
    if (ProcRank == 0) {
        cout << fixed << setprecision(4);
        cout << "MPI Calc time (N=" << N << ", procs=" << ProcNum << "): " << (end_time - start_time) << " sec" << endl;
        
        double ops = 2.0 * N * N * N;
        cout << "Performance: " << (ops / ((end_time - start_time) * 1e9)) << " GFLOPS" << endl;
        
        save_matrix(A, N, "matrix_A_" + to_string(N) + ".txt");
        save_matrix(B, N, "matrix_B_" + to_string(N) + ".txt");
        save_matrix(C, N, "matrix_C_" + to_string(N) + ".txt");
        
        delete [] A;
        delete [] B;
        delete [] C;
    }
    
    MPI_Finalize();
    return 0;
}