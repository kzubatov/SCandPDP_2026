NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME) $(NAME)_omp $(NAME)_mpi $(NAME)_mpi_omp
CFLAGS=-Wall -Wextra -O3 -std=gnu11
LDLIBS=-lm
.RECIPEPREFIX=:
MPICC=mpicc
MPIEXEC=mpirun

GRIDS=128 256 512
LS=1 pi
THREADS=2 4 8
T=0.01
K=20
WTIME=00:10
MPI_PROCS=2 4 8
HYBRID_THREADS=2 4 8

.PHONY: clean all test_local test_polus test_correctness_local \
    run_starling run_starling_omp run_starling_mpi run_starling_omp_mpi

all: $(GENERATES)

$(NAME): main.c mpiStub.c helpers.h mpiStub.h
:   $(CC) $(CFLAGS) $^ -o $@ $(LDLIBS) -DMPI_STUB

$(NAME)_omp: main.c mpiStub.c helpers.h mpiStub.h
:   $(CC) -fopenmp $(CFLAGS) $^ -o $@ $(LDLIBS) -DMPI_STUB

$(NAME)_mpi: main.c helpers.h
:   $(MPICC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(NAME)_mpi_omp: main.c helpers.h
:   $(MPICC) -fopenmp $(CFLAGS) $^ -o $@ $(LDLIBS)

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
:     done; \
:   done

BSUB=bsub
OUT=results_polus_$(1)_$(4)_$(2)_$(T)_$(K)
SEQ=$(BSUB) -n 1 -W $(WTIME) -oo $(OUT).txt -eo $(OUT).err "./$(NAME) $(1) $(3) $(3) $(3) $(T) $(K)"
OMP=$(BSUB) -n $(5) -W $(WTIME) -oo $(OUT).txt -eo $(OUT).err "OMP_NUM_THREADS=$(4) ./$(NAME)_omp $(1) $(3) $(3) $(3) $(T) $(K)"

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
:		rm -rf $(TRASH) $(GENERATES)

test_correctness_local: all
:   @set -eu; \
:   tmp=$$(mktemp -d); \
:   trap 'rm -rf "$$tmp"' EXIT HUP INT TERM; \
:   for L in $(LS); do \
:     if [ "$$L" = pi ]; then LV=3.14159265358979; else LV=$$L; fi; \
:     for N in $(GRIDS); do \
:       echo "== correctness N=$$N L=$$L"; \
:       ./$(NAME) $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/reference"; \
:       for P in $(THREADS); do \
:         echo "  OpenMP threads=$$P"; \
:         OMP_NUM_THREADS=$$P ./$(NAME)_omp $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/actual"; \
:         diff -u "$$tmp/reference" "$$tmp/actual"; \
:       done; \
:       for P in $(MPI_PROCS); do \
:         echo "  MPI processes=$$P"; \
:         $(MPIEXEC) --oversubscribe -np $$P ./$(NAME)_mpi $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/actual"; \
:         diff -u "$$tmp/reference" "$$tmp/actual"; \
:         for H in $(HYBRID_THREADS); do \
:           echo "  MPI+OpenMP processes=$$P threads=$$H"; \
:           OMP_NUM_THREADS=$$H $(MPIEXEC) --oversubscribe -np $$P ./$(NAME)_mpi_omp $$N $$LV $$LV $$LV $(T) $(K) > "$$tmp/actual"; \
:           diff -u "$$tmp/reference" "$$tmp/actual"; \
:         done; \
:       done; \
:     done; \
:   done; \
:   echo "All correctness checks passed"
