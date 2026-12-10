import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('mpi_results.csv')

# График 1: Время
plt.figure(figsize=(10, 6))
for procs in [1, 2, 4, 8]:
    subset = df[df['Processes'] == procs]
    plt.plot(subset['N'], subset['Time_s'], marker='o', label=f'{procs} процессов')

plt.title('Зависимость времени выполнения от размера матрицы (MPI)')
plt.xlabel('Размер матрицы (N)')
plt.ylabel('Время (секунды)')
plt.yscale('log')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.savefig('mpi_time_plot.png', dpi=300, bbox_inches='tight')
plt.close()

# График 2: Ускорение для N=2000
plt.figure(figsize=(8, 5))
subset_n = df[df['N'] == 2000]
plt.plot(subset_n['Processes'], subset_n['Speedup'], marker='s', color='green', linewidth=2, label='Фактическое ускорение')
plt.plot(subset_n['Processes'], subset_n['Processes'], linestyle='--', color='gray', label='Идеальное ускорение')

plt.title('Ускорение от количества процессов (N=2000)')
plt.xlabel('Количество процессов')
plt.ylabel('Ускорение (разы)')
plt.xticks([1, 2, 4, 8])
plt.grid(True, ls="--")
plt.legend()
plt.savefig('mpi_speedup_plot.png', dpi=300, bbox_inches='tight')
plt.close()

print("Графики MPI сохранены!")