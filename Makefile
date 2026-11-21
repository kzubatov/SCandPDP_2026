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

.PHONY: clean all test_local test_polus

all: $(NAME) $(NAME)_omp

$(NAME): main.c mpiStub.c helpers.h
:   $(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(NAME)_omp: main.c mpiStub.c helpers.h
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

clean:
:		rm -rf $(TRASH) $(GENERATES)