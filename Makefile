NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME) $(NAME)_omp
CFLAGS=-lm -Wall -Wextra -O3
.RECIPEPREFIX=:

.PHONY: clean all

all: $(NAME) $(NAME)_omp

$(NAME): main.c
:   $(CC) -lm $(CFLAGS) $^ -o $@

$(NAME)_omp: main.c
:   $(CC) -lm -fopenmp $(CFLAGS) $^ -o $@

clean:
:		rm -rf $(TRASH) $(GENERATES)