NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME) $(NAME)_omp
CFLAGS=-lm -Wall -Wextra -O3 -std=gnu11
.RECIPEPREFIX=:

.PHONY: clean all

all: $(NAME) $(NAME)_omp

$(NAME): main.c
:   $(CC) $(CFLAGS) $^ -o $@

$(NAME)_omp: main.c
:   $(CC) -fopenmp $(CFLAGS) $^ -o $@

clean:
:		rm -rf $(TRASH) $(GENERATES)