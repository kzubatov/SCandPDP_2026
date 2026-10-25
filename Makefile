NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME) $(NAME)_omp
CFLAGS=-Wall -Wextra -O3 -std=gnu11
LDLIBS=-lm
.RECIPEPREFIX=:

GRIDS=128 256 512
LS=1 pi
THREADS=2 4 8
T=0.01
K=20
WTIME=00:10
MPISUBMIT=mpisubmit.pl

.PHONY: clean all test_local test_polus

all: $(NAME) $(NAME)_omp

$(NAME): main.c
:   $(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(NAME)_omp: main.c
:   $(CC) -fopenmp $(CFLAGS) $^ -o $@ $(LDLIBS)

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

test_polus: all
:   @for L in $(LS); do \
:     if [ "$$L" = pi ]; then LV=3.14159265358979; else LV=$$L; fi; \
:     for N in $(GRIDS); do \
:       out=results_polus_$${N}_1_$${L}_$(T)_$(K); \
:       $(MPISUBMIT) -p 1 -t 1 -w $(WTIME) --stdout $$out.txt --stderr $$out.err \
:         ./$(NAME) -- $$N $$LV $$LV $$LV $(T) $(K) || exit 1; \
:       for P in $(THREADS); do \
:         out=results_polus_$${N}_$${P}_$${L}_$(T)_$(K); \
:         $(MPISUBMIT) -p 1 -t $$P -w $(WTIME) --stdout $$out.txt --stderr $$out.err \
:           ./$(NAME)_omp -- $$N $$LV $$LV $$LV $(T) $(K) || exit 1; \
:       done; \
:     done; \
:   done

clean:
:		rm -rf $(TRASH) $(GENERATES)