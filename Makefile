NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME) $(NAME)_omp $(NAME)_mpi $(NAME)_mpi_omp $(NAME)_mpi_cuda
CORRECTNESS_GENERATES=$(addsuffix _correctness,$(GENERATES))
CPU_SOURCES=main.c solver.c solver_cpu.c
CPU_HEADERS=profile.h solver.h solver_internal.h helpers.h
CFLAGS=-Wall -Wextra -O3 -std=gnu11
LDLIBS=-lm
.RECIPEPREFIX=:
MPICC=mpicc
MPIEXEC=mpirun
CUDA_MPIEXEC ?= $(MPIEXEC)
NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3

MPI_CUDA_HOST_OBJECTS=main_mpi_cuda.o solver_mpi_cuda.o
MPI_CUDA_CORRECTNESS_HOST_OBJECTS=main_mpi_cuda_correctness.o solver_mpi_cuda_correctness.o
MPI_CUDA_CORRECTNESS_OBJECTS=$(MPI_CUDA_CORRECTNESS_HOST_OBJECTS) solver_mpi_cuda_device_correctness.o
CUDA_CPPFLAGS=$(CPPFLAGS) $(filter -D% -U% -I%,$(CFLAGS))
CUDA_ERROR_ATOL ?= $(if $(filter -DUSE_FLOAT -DUSE_FLOAT=%,$(CUDA_CPPFLAGS)),5e-7,1e-12)

GRIDS=128 256 512
LS=1 pi
THREADS=2 4 8
T=0.01
K=20
WTIME=00:10
MPI_PROCS=2 4 8
CUDA_MPI_PROCS ?= 1
HYBRID_THREADS=2 4 8

.PHONY: clean all test_local test_polus test_correctness_local \
    run_starling run_starling_omp run_starling_mpi run_starling_omp_mpi

all: $(GENERATES)

$(CORRECTNESS_GENERATES) $(MPI_CUDA_CORRECTNESS_OBJECTS): private override CPPFLAGS += -DTEST_CORRECTNESS

$(NAME) $(NAME)_correctness: $(CPU_SOURCES) $(CPU_HEADERS) mpiStub.c mpiStub.h
:   $(CC) $(CPPFLAGS) $(CFLAGS) -DMPI_STUB $(filter %.c,$^) -o $@ $(LDLIBS)

$(NAME)_omp $(NAME)_omp_correctness: $(CPU_SOURCES) $(CPU_HEADERS) mpiStub.c mpiStub.h
:   $(CC) $(CPPFLAGS) $(CFLAGS) -fopenmp -DMPI_STUB $(filter %.c,$^) -o $@ $(LDLIBS)

$(NAME)_mpi $(NAME)_mpi_correctness: $(CPU_SOURCES) $(CPU_HEADERS)
:   $(MPICC) $(CPPFLAGS) $(CFLAGS) $(filter %.c,$^) -o $@ $(LDLIBS)

$(NAME)_mpi_omp $(NAME)_mpi_omp_correctness: $(CPU_SOURCES) $(CPU_HEADERS)
:   $(MPICC) $(CPPFLAGS) $(CFLAGS) -fopenmp $(filter %.c,$^) -o $@ $(LDLIBS)

$(NAME)_mpi_cuda: $(MPI_CUDA_HOST_OBJECTS) solver_mpi_cuda_device.o
$(NAME)_mpi_cuda_correctness: $(MPI_CUDA_CORRECTNESS_OBJECTS)
$(NAME)_mpi_cuda $(NAME)_mpi_cuda_correctness:
:   $(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) $^ -o $@ $(LDLIBS)

$(MPI_CUDA_HOST_OBJECTS): %_mpi_cuda.o: %.c $(CPU_HEADERS) Makefile
:   $(HOST_COMP) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(MPI_CUDA_CORRECTNESS_HOST_OBJECTS): %_mpi_cuda_correctness.o: %.c $(CPU_HEADERS) Makefile
:   $(HOST_COMP) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

solver_mpi_cuda_device.o solver_mpi_cuda_device_correctness.o: solver_cuda.cu $(CPU_HEADERS) Makefile
:   $(NVCC) $(CUDA_CPPFLAGS) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX -c $< -o $@

test_local: all
:   @for L in $(LS); do \
:     if [ "$$L" = pi ]; then LV=3.14159265358979; else LV=$$L; fi; \
:     for N in $(GRIDS); do \
:       echo "== local N=$$N L=$$L threads=1"; \
:       ./$(NAME) $$N $$LV $$LV $$LV $(T) $(K) \
:         > results_local_$${N}_1_$${L}_$(T)_$(K).txt || exit 1; \
:       for P in $(THREADS); do \
:         echo "== local N=$$N L=$$L threads=$$P"; \
:         OMP_NUM_THREADS=$$P ./$(NAME)_omp $$N $$LV $$LV $$LV $(T) $(K) \
:           > results_local_$${N}_$${P}_$${L}_$(T)_$(K).txt || exit 1; \
:       done; \
:       echo "== local N=$$N L=$$L MPI+CUDA processes=$(CUDA_MPI_PROCS)"; \
:       $(CUDA_MPIEXEC) -np $(CUDA_MPI_PROCS) ./$(NAME)_mpi_cuda $$N $$LV $$LV $$LV $(T) $(K) \
:         > results_local_$${N}_mpi_cuda_$(CUDA_MPI_PROCS)_$${L}_$(T)_$(K).txt || exit 1; \
:     done; \
:   done

BSUB=bsub
OUT=results_polus_$(1)_$(4)_$(2)_$(T)_$(K)$(POLUS_CPU_SUFFIX)
POLUS_CPU_JOB=$(BSUB) -n $(5) -W $(WTIME) -R "span[hosts=1]" -oo $(OUT).txt -eo $(OUT).err
SEQ=$(POLUS_CPU_JOB) "./$(NAME) $(1) $(3) $(3) $(3) $(T) $(K)"
OMP=$(POLUS_CPU_JOB) "OMP_NUM_THREADS=$(4) ./$(NAME)_omp $(1) $(3) $(3) $(3) $(T) $(K)"

RUNS=$(call SEQ,$(1),$(2),$(3),1,1); \
  $(call OMP,$(1),$(2),$(3),2,1); \
  $(call OMP,$(1),$(2),$(3),4,1); \
  $(call OMP,$(1),$(2),$(3),8,1); \
  $(call OMP,$(1),$(2),$(3),16,2); \
  $(call OMP,$(1),$(2),$(3),32,4); \
  $(call OMP,$(1),$(2),$(3),64,8); \
  $(call OMP,$(1),$(2),$(3),128,16); \
  $(call OMP,$(1),$(2),$(3),160,20)

test_polus: all
:   $(call RUNS,128,1,1)
:   $(call RUNS,256,1,1)
:   $(call RUNS,512,1,1)
:   $(call RUNS,128,pi,3.14159265358979)
:   $(call RUNS,256,pi,3.14159265358979)
:   $(call RUNS,512,pi,3.14159265358979)

# CPU baselines for the two-GPU runs. POWER8 uses 8 hardware threads per core.
POLUS_CPU_GRIDS ?= 768 1024
.PHONY: test_polus_cpu_large
test_polus_cpu_large: POLUS_CPU_SUFFIX = _%J
test_polus_cpu_large: $(NAME) $(NAME)_omp
:   @set -eu; \
:   for L in $(LS); do \
:     if [ "$$L" = pi ]; then LV=3.14159265358979; else LV=$$L; fi; \
:     for N in $(POLUS_CPU_GRIDS); do \
:       $(call SEQ,$${N},$${L},$$LV,1,1); \
:       $(call OMP,$${N},$${L},$$LV,160,20); \
:     done; \
:   done

# IBM Polus LSF: https://hpc.cs.msu.ru/node/250
POLUS_GPU_GRIDS ?= 960
POLUS_GPU_MPIEXEC ?= $(CUDA_MPIEXEC) -gpu
NVIDIA_SMI ?= 0
SMI_INTERVAL ?= 1.0

# Keep the script single-quoted in the LSF command so only the worker expands it.
POLUS_GPU_MONITOR = log="$${1}_$${LSB_JOBID:-$$$$}.csv"; shift; \
  stdbuf -oL nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used \
    --format=csv -l $(SMI_INTERVAL) > "$$log" & pid=$$!; \
  cleanup() { kill "$$pid" 2>/dev/null || :; wait "$$pid" 2>/dev/null || :; }; \
  trap cleanup EXIT; trap "exit 129" HUP; trap "exit 130" INT; trap "exit 143" TERM; \
  "$$@"

.PHONY: test_polus_gpu test_polus_gpu_1 test_polus_gpu_2
test_polus_gpu: test_polus_gpu_1 test_polus_gpu_2

test_polus_gpu_1 test_polus_gpu_2: test_polus_gpu_%: $(NAME)_mpi_cuda
:   @set -eu; \
:   monitor='$(POLUS_GPU_MONITOR)'; \
:   for L in $(LS); do \
:     if [ "$$L" = pi ]; then LV=3.14159265358979; else LV=$$L; fi; \
:     for N in $(POLUS_GPU_GRIDS); do \
:       prefix=results_polus_mpi_cuda_$${N}_$*_$${L}_$(T)_$(K); \
:       cmd="$(POLUS_GPU_MPIEXEC) -np $* env CUDA_VISIBLE_DEVICES=$(if $(filter 1,$*),0,0$(comma)1) ./$(NAME)_mpi_cuda $$N $$LV $$LV $$LV $(T) $(K)"; \
:       if [ "$(NVIDIA_SMI)" = 1 ]; then \
:         cmd="sh -c '$$monitor' monitor $$prefix $$cmd"; \
:       fi; \
:       $(BSUB) -n $* -W $(WTIME) -R "span[hosts=1]" \
:         -q "normal" \
:         -gpu "num=$*:mode=exclusive_process" \
:         -oo "$${prefix}_%J.txt" -eo "$${prefix}_%J.err" "$$cmd"; \
:     done; \
:   done

# Load mpi/mpich/4.3.0 before building MPI versions.
SBATCH ?= sbatch
STARLING_PARTITION ?= high

define STARLING_RUNS
@set -eu; \
for L in $(LS); do \
  if [ "$$L" = pi ]; then LV=3.14159265358979; else LV=$$L; fi; \
  for N in $(GRIDS); do \
    for P in $(2); do \
      for H in $(3); do \
        echo "== Starling $(1): N=$$N L=$$L MPI=$$P OMP=$$H"; \
        $(SBATCH) -p $(STARLING_PARTITION) -n $$P -c $$H \
          -t $(WTIME):00 --job-name=$(1) \
          --output=results_starling_$(1)_$${N}_$${P}_$${H}_$${L}_$(T)_$(K)_%j.out \
          --export=ALL,OMP_NUM_THREADS=$$H \
          --wrap="srun ./$(1) $$N $$LV $$LV $$LV $(T) $(K)"; \
      done; \
    done; \
  done; \
done
endef

run_starling: $(NAME)
:   $(call STARLING_RUNS,$(NAME),1,1)

run_starling_omp: $(NAME)_omp
:   $(call STARLING_RUNS,$(NAME)_omp,1,$(THREADS))

run_starling_mpi: $(NAME)_mpi
:   $(call STARLING_RUNS,$(NAME)_mpi,$(MPI_PROCS),1)

run_starling_omp_mpi: $(NAME)_mpi_omp
:   $(call STARLING_RUNS,$(NAME)_mpi_omp,$(MPI_PROCS),$(HYBRID_THREADS))

clean:
:		rm -rf $(TRASH) $(GENERATES) $(CORRECTNESS_GENERATES)

test_correctness_local: $(CORRECTNESS_GENERATES)
:   @set -eu; \
:   tmp=$$(mktemp -d); \
:   trap 'rm -rf "$$tmp"' EXIT HUP INT TERM; \
:   for L in $(LS); do \
:     if [ "$$L" = pi ]; then LV=3.14159265358979; else LV=$$L; fi; \
:     for N in $(GRIDS); do \
:       echo "== correctness N=$$N L=$$L"; \
:       ./$(NAME)_correctness $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/reference"; \
:       for P in $(THREADS); do \
:         echo "  OpenMP threads=$$P"; \
:         OMP_NUM_THREADS=$$P ./$(NAME)_omp_correctness $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/actual"; \
:         diff -u "$$tmp/reference" "$$tmp/actual"; \
:       done; \
:       for P in $(MPI_PROCS); do \
:         echo "  MPI processes=$$P"; \
:         $(MPIEXEC) --oversubscribe -np $$P ./$(NAME)_mpi_correctness $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/actual"; \
:         diff -u "$$tmp/reference" "$$tmp/actual"; \
:         for H in $(HYBRID_THREADS); do \
:           echo "  MPI+OpenMP processes=$$P threads=$$H"; \
:           OMP_NUM_THREADS=$$H $(MPIEXEC) --oversubscribe -np $$P ./$(NAME)_mpi_omp_correctness $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/actual"; \
:           diff -u "$$tmp/reference" "$$tmp/actual"; \
:         done; \
:       done; \
:       echo "  MPI+CUDA processes=$(CUDA_MPI_PROCS)"; \
:       $(CUDA_MPIEXEC) -np $(CUDA_MPI_PROCS) ./$(NAME)_mpi_cuda_correctness $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/actual"; \
:       LC_ALL=C awk -v atol="$(CUDA_ERROR_ATOL)" ' \
:         NF != 3 || $$1 != "Max" || $$2 != "error:" || \
:           $$3 !~ /^[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$$/ { invalid = 1; next } \
:         FILENAME == ARGV[1] { expected = $$3 + 0; ++reference_lines; next } \
:         { actual = $$3 + 0; ++actual_lines } \
:         END { \
:           if (invalid || reference_lines != 1 || actual_lines != 1) { \
:             print "Invalid Max error output from CPU or MPI+CUDA"; \
:             exit 2; \
:           } \
:           delta = actual - expected; \
:           if (delta < 0) delta = -delta; \
:           if (delta > atol + 1e-5 * expected) { \
:             printf "MPI+CUDA error mismatch: CPU=%g GPU=%g\n", expected, actual; \
:             exit 1; \
:           } \
:         }' "$$tmp/reference" "$$tmp/actual"; \
:     done; \
:   done; \
:   echo "All correctness checks passed"
