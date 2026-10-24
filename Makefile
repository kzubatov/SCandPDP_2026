NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME)
CFLAGS=-lm -Wall -Wextra -O3
.RECIPEPREFIX=:

.PHONY: clean all

all: $(NAME)

$(NAME): main.c
:   $(CC) -lm $(CFLAGS) $^ -o $@

clean:
:		rm -rf $(TRASH) $(GENERATES)