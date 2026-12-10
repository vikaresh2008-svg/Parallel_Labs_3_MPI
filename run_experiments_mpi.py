import subprocess
import csv
import re

# Размеры матриц и количество процессов для тестов
sizes = [200, 400, 800, 1200, 1600, 2000]
procs_list = [1, 2, 4, 8]

# Путь к exe-файлу (он лежит в папке matMulMPI\x64\Release)
exe_path = "./matMulMPI/x64/Release/matMulMPI.exe"

results = []
print(f"{'N':>5} | {'Procs':>5} | {'Time (s)':>10} | {'GFLOPS':>8} | {'Speedup':>8}")
print("-" * 50)

baseline_times = {}

for N in sizes:
    for P in procs_list:
        # Запускаем mpiexec
        cmd = ["mpiexec", "-n", str(P), exe_path, str(N)]
        try:
            process = subprocess.run(cmd, capture_output=True, text=True, check=True, shell=True)
            output = process.stdout
        except Exception as e:
            print(f"Error running for N={N}, P={P}: {e}")
            continue

        # Парсим вывод
        time_match = re.search(r"MPI Calc time .*?:\s+([\d\.]+)\s+sec", output)
        gflops_match = re.search(r"Performance:\s+([\d\.]+)\s+GFLOPS", output)
        
        if time_match and gflops_match:
            elapsed = float(time_match.group(1))
            gflops = float(gflops_match.group(1))
            
            if P == 1:
                baseline_times[N] = elapsed
                
            speedup = baseline_times[N] / elapsed if N in baseline_times else 0.0
            
            print(f"{N:>5} | {P:>5} | {elapsed:>10.4f} | {gflops:>8.2f} | {speedup:>8.2f}x")
            
            results.append({
                "N": N,
                "Processes": P,
                "Time_s": elapsed,
                "GFLOPS": gflops,
                "Speedup": round(speedup, 2)
            })

# Сохраняем в CSV
with open("mpi_results.csv", "w", newline='') as f:
    writer = csv.DictWriter(f, fieldnames=["N", "Processes", "Time_s", "GFLOPS", "Speedup"])
    writer.writeheader()
    writer.writerows(results)

print("-" * 50)
print("Эксперименты завершены! Результаты сохранены в mpi_results.csv")