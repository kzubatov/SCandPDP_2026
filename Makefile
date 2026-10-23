NAME=Solver
TRASH=*.o *~ o.*
GENERATES=$(NAME)
.RECIPEPREFIX=:

.PHONY: clean all

all: $(NAME)

$(NAME): main.c
:		$(CC) $^ -o $@

clean:
:		rm -rf $(TRASH) $(GENERATES)