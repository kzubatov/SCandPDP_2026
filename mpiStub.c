#include "helpers.h"

#include <mpi.h>
#include <time.h>

struct ompi_predefined_communicator_t
{
}; // stub
struct ompi_predefined_communicator_t ompi_mpi_comm_world = {};
struct ompi_predefined_communicator_t ompi_mpi_comm_null = {};

struct ompi_predefined_datatype_t
{
};
struct ompi_predefined_datatype_t ompi_mpi_double = {};
struct ompi_predefined_datatype_t ompi_mpi_float = {};
struct ompi_predefined_datatype_t ompi_mpi_datatype_null = {};

struct ompi_predefined_op_t
{
};
struct ompi_predefined_op_t ompi_mpi_op_max = {};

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

OMPI_DECLSPEC double MPI_Wtime()
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

OMPI_DECLSPEC int MPI_Comm_rank(MPI_Comm comm, int* rank)
{
  G_UNUSED(comm);
  *rank = 0;
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Comm_size(MPI_Comm comm, int* size)
{
  G_UNUSED(comm);
  *size = 1;
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Barrier(MPI_Comm comm)
{
  G_UNUSED(comm);
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Dims_create(int nnodes, int ndims, int dims[])
{
  G_ASSERT(nnodes == 1);
  for (int i = 0; i < ndims; ++i)
    dims[i] = 1;
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Cart_coords(MPI_Comm comm, int rank, int maxdims, int coords[])
{
  G_UNUSED(comm);
  G_ASSERT(rank == 0);
  for (int i = 0; i < maxdims; ++i)
    coords[i] = 0;
  return MPI_SUCCESS;
}

int g_periods[3] = {0};

OMPI_DECLSPEC int MPI_Cart_get(MPI_Comm comm, int maxdims, int dims[], int periods[], int coords[])
{
  G_UNUSED(comm);
  G_ASSERT(maxdims <= 3);
  for (int i = 0; i < maxdims; ++i)
  {
    dims[i] = 1;
    periods[i] = g_periods[i];
    coords[i] = 0;
  }
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Cart_create(
  MPI_Comm old_comm,
  int ndims,
  const int dims[],
  const int periods[],
  int reorder,
  MPI_Comm* comm_cart)
{
  G_UNUSED(old_comm);
  G_UNUSED(reorder);
  G_UNUSED(dims);
  for (int i = 0; i < ndims; ++i)
    g_periods[i] = periods[i];
  *comm_cart = MPI_COMM_WORLD;
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Cart_shift(
  MPI_Comm comm, int direction, int disp, int* rank_source, int* rank_dest)
{
  G_UNUSED(comm);
  G_UNUSED(direction);
  G_UNUSED(disp);
  *rank_source = *rank_dest = MPI_PROC_NULL;
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Type_create_subarray(
  int ndims,
  const int size_array[],
  const int subsize_array[],
  const int start_array[],
  int order,
  MPI_Datatype oldtype,
  MPI_Datatype* newtype)
{
  G_UNUSED(ndims);
  G_UNUSED(size_array);
  G_UNUSED(subsize_array);
  G_UNUSED(start_array);
  G_UNUSED(order);
  *newtype = oldtype;
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Type_commit(MPI_Datatype* type)
{
  G_UNUSED(type);
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Isend(
  const void* buf,
  int count,
  MPI_Datatype datatype,
  int dest,
  int tag,
  MPI_Comm comm,
  MPI_Request* request)
{
  G_UNUSED(buf);
  G_UNUSED(count);
  G_UNUSED(datatype);
  G_ASSERT(dest == MPI_PROC_NULL);
  G_UNUSED(tag);
  G_UNUSED(comm);
  G_UNUSED(request);
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Irecv(
  void* buf,
  int count,
  MPI_Datatype datatype,
  int source,
  int tag,
  MPI_Comm comm,
  MPI_Request* request)
{
  G_UNUSED(buf);
  G_UNUSED(count);
  G_UNUSED(datatype);
  G_ASSERT(source == MPI_PROC_NULL);
  G_UNUSED(tag);
  G_UNUSED(comm);
  G_UNUSED(request);
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Reduce(
  const void* sendbuf,
  void* recvbuf,
  int count,
  MPI_Datatype datatype,
  MPI_Op op,
  int root,
  MPI_Comm comm)
{
  G_UNUSED(op);
  G_UNUSED(root);
  G_UNUSED(comm);
  G_ASSERT(datatype == MPI_FLOAT || datatype == MPI_DOUBLE);
  for (int i = 0; i < count; ++i)
  {
    if (datatype == MPI_FLOAT)
    {
      ((float*)recvbuf)[i] = ((float*)sendbuf)[i];
    }
    else
    {
      ((double*)recvbuf)[i] = ((double*)sendbuf)[i];
    }
  }
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Waitall(
  int count, MPI_Request array_of_requests[], MPI_Status* array_of_statuses)
{
  G_UNUSED(count);
  G_UNUSED(array_of_requests);
  G_UNUSED(array_of_statuses);
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Type_free(MPI_Datatype* type)
{
  G_UNUSED(type);
  return MPI_SUCCESS;
}

OMPI_DECLSPEC int MPI_Comm_free(MPI_Comm* comm)
{
  G_UNUSED(comm);
  return MPI_SUCCESS;
}
