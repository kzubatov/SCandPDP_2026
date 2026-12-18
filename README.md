## Запуск

Все команды выполняются из корня проекта в Linux. Для сборки нужны GNU Make,
компилятор C с поддержкой OpenMP и MPI с обёрткой `mpicc`. Для версии с GPU
дополнительно нужен CUDA Toolkit с компилятором `nvcc`.

### Сборка

```sh
# Только CPU
make Solver Solver_omp Solver_mpi Solver_mpi_omp

# Все пять реализаций, включая MPI + CUDA для Tesla P100
make all ARCH=sm_60 HOST_COMP=mpicc
```

При смене архитектуры GPU или флагов компиляции добавьте `-B` для пересборки.
Все версии принимают аргументы `N Lx Ly Lz T K`. Например, для сетки
с 128 интервалами по каждой оси, единичного куба и 20 шагов по времени
до момента `T = 0.01` последовательная версия запускается так:

```sh
./Solver 128 1 1 1 0.01 20
```

### Локальная проверка корректности

Запустите проверку на машине с Open MPI и доступным GPU. Укажите в `ARCH`
архитектуру установленного GPU. Цель собирает отдельные исполняемые файлы
с суффиксом `_correctness`. В командах запуска MPI используется параметр
Open MPI `--oversubscribe`.

```sh
# Быстрая проверка всех пяти версий
make -B test_correctness_local ARCH=sm_60 GRIDS=128 LS=1 THREADS=2 MPI_PROCS=2 HYBRID_THREADS=2 CUDA_MPI_PROCS=1

# Полная проверка с параметрами Makefile по умолчанию
make -B test_correctness_local ARCH=sm_60
```

Для CPU проверяется совпадение вывода с последовательной версией через
`diff`. Для MPI + CUDA значения `Max error` сравниваются с допуском.
При успешном завершении выводится `All correctness checks passed`.

### Starling

Перед сборкой загрузите модуль MPI. Каждая цель собирает соответствующую
версию и отправляет задания в очередь Slurm через `sbatch`.

```sh
module load mpi/mpich/4.3.0
make run_starling
make run_starling_omp THREADS="2 4 8 16 24 32 48 64"
make run_starling_mpi MPI_PROCS="2 4 8 16 24 32 48 64"
make run_starling_omp_mpi MPI_PROCS="2 4 8" HYBRID_THREADS="2 4 8"
```

Для гибридной версии перебираются все сочетания числа MPI-процессов
и потоков OpenMP на процесс. По умолчанию используются,
`GRIDS="128 256 512"`, `LS="1 pi"`, `T=0.01` и `K=20`.
Для одного пробного запуска можно выполнить `make run_starling GRIDS=128 LS=1`.
Вывод сохраняется в файлах `results_starling_*.out`.

### Polus

Задания отправляются в очередь LSF через `bsub`. Перед сборкой проверьте,
что доступны `mpicc`, `mpirun` и `nvcc`. 

```sh
make -B all ARCH=sm_60 HOST_COMP=mpicc

# Solver и OpenMP на 2, 4, 8, 16, 32, 64, 128 и 160 потоках
# для N = 128, 256, 512 и L = 1, pi
make test_polus

# Solver и OpenMP на 160 потоках для больших сеток
make test_polus_cpu_large POLUS_CPU_GRIDS="768 1024"

# MPI + CUDA на одном и двух GPU
make test_polus_gpu_1 POLUS_GPU_GRIDS="256 512 768"
make test_polus_gpu_2 POLUS_GPU_GRIDS="256 512 768 1024" comma=,
```

Цель `test_polus` зависит от `all`, поэтому для неё нужен и компилятор CUDA.
В этой цели размеры сеток и значения `L` заданы явно. Для остальных целей
Polus можно ограничить набор значений `L` параметром `LS`.
Параметр `comma=,` задаёт разделитель в `CUDA_VISIBLE_DEVICES=0,1`.
При `N=1024` для расчёта в двойной точности на Polus нужны два GPU.

Команда `bjobs` показывает состояние заданий. Результаты сохраняются
в `results_polus_*.txt`, сообщения об ошибках — в `results_polus_*.err`.
Дождитесь окончания заданий перед пересборкой с другими флагами.

## MPI + CUDA

```sh
make Solver_mpi_cuda ARCH=sm_60
mpirun -gpu -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```

`#define CUDA_ALLOW_GPU_SHARING` повзовляет использовать один девайс для множества процессов, для отладки.

```sh
make -B Solver_mpi_cuda ARCH=sm_120 CPPFLAGS='-DCUDA_ALLOW_GPU_SHARING -DVERBOSE'
CUDA_VISIBLE_DEVICES=0 mpirun -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```

## Замеры времени

Для всех реализаций через `-DPROFILE`. 

```sh
make -B all ARCH=sm_60 HOST_COMP=mpicc CPPFLAGS=-DPROFILE
./Solver 128 1 1 1 0.01 20
OMP_NUM_THREADS=8 ./Solver_omp 128 1 1 1 0.01 20
mpirun -np 4 ./Solver_mpi 128 1 1 1 0.01 20
OMP_NUM_THREADS=4 mpirun -np 2 ./Solver_mpi_omp 128 1 1 1 0.01 20
mpirun -gpu -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```

Процесс 0 печатает строки `profile <поле> <секунды>`. Время суммируется по вызовам внутри процесса, затем для каждого поля выбирается максимум по процессам. Неиспользуемые счётчики равны нулю. В сборках `TEST_CORRECTNESS` профилирование отключено.

| Поле | Описание |
|---|---|
| `total_root` | От входа в main до возврата из MPI_Finalize, включая сбор статистики |
| `init`, `cleanup`, `finalize_root` | Инициализация до готовности решателя, освобождение памяти и коммуникатора, завершение MPI |
| `solve` | Время от нулевого слоя до конца последнего шага, соответствует строке Total time |
| `zero_step`, `first_update`, `next_update` | Нулевой слой, обновление первого слоя, все последующие обновления. На CPU обновление включает вычисление погрешности |
| `mpi_post`, `mpi_wait`, `mpi_reduce` | Постановка обменов, MPI_Waitall, глобальная редукция погрешности |
| `gpu_memset`, `h2d_init` | Обнуление слоёв и загрузка таблиц синусов при инициализации |
| `pack`, `unpack`, `copy_plane` | Упаковка, распаковка и локальное копирование граней на GPU |
| `d2h_halo`, `h2d_halo` | Явные копирования граней через хост. Внутренние копирования MPI сюда не входят |
| `host_halo_sync` | Ожидание на CPU готовности буферов перед MPI_Isend |
| `halo_wait` | Интервал в compute_stream вокруг ожидания halos_ready |
| `reduce_error`, `reduce_partials`, `d2h_error` | Первый проход по сетке, последующие проходы редукции, возврат максимума на CPU |

Интервалы CUDA измеряются событиями в соответствующих потоках.
