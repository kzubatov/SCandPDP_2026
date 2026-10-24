NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME)
.RECIPEPREFIX=:

.PHONY: clean all

all: $(NAME)

$(NAME): main.c
:   $(CC) -lm -Wall -Wextra -Werror -O3 $^ -o $@

clean:
:		rm -rf $(TRASH) $(GENERATES)