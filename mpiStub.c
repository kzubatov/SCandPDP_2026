#include "helpers.h"

#include <mpi.h>

OMPI_DECLSPEC int MPI_Init(int* argc, char*** argv)
{
  G_UNUSED(argc);
  G_UNUSED(argv);
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Finalize()
{
  return MPI_SUCCESS;
}
