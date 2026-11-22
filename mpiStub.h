#ifndef MPI_STUB_H
#define MPI_STUB_H

typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;
typedef int MPI_Request;
typedef int MPI_Status;

#define MPI_SUCCESS       0
#define MPI_PROC_NULL    (-1)
#define MPI_COMM_NULL     0
#define MPI_COMM_WORLD    1
#define MPI_DATATYPE_NULL 0
#define MPI_FLOAT         1
#define MPI_DOUBLE        2
#define MPI_MAX           1
#define MPI_ORDER_C       0
#define MPI_STATUSES_IGNORE ((MPI_Status*)0)
#define MPI_STATUS_IGNORE   ((MPI_Status*)0)

#ifdef __cplusplus
extern "C" {
#endif

int MPI_Init(int* argc, char*** argv);
int MPI_Finalize(void);
double MPI_Wtime(void);
int MPI_Comm_rank(MPI_Comm comm, int* rank);
int MPI_Comm_size(MPI_Comm comm, int* size);
int MPI_Barrier(MPI_Comm comm);
int MPI_Dims_create(int nnodes, int ndims, int dims[]);
int MPI_Cart_coords(MPI_Comm comm, int rank, int maxdims, int coords[]);
int MPI_Cart_get(MPI_Comm comm, int maxdims, int dims[], int periods[], int coords[]);
int MPI_Cart_create(MPI_Comm old_comm, int ndims, const int dims[],
                    const int periods[], int reorder, MPI_Comm* comm_cart);
int MPI_Cart_shift(MPI_Comm comm, int direction, int disp,
                   int* rank_source, int* rank_dest);
int MPI_Type_create_subarray(int ndims, const int size_array[],
                             const int subsize_array[], const int start_array[],
                             int order, MPI_Datatype oldtype, MPI_Datatype* newtype);
int MPI_Type_commit(MPI_Datatype* type);
int MPI_Isend(const void* buf, int count, MPI_Datatype datatype,
              int dest, int tag, MPI_Comm comm, MPI_Request* request);
int MPI_Irecv(void* buf, int count, MPI_Datatype datatype,
              int source, int tag, MPI_Comm comm, MPI_Request* request);
int MPI_Reduce(const void* sendbuf, void* recvbuf, int count,
               MPI_Datatype datatype, MPI_Op op, int root, MPI_Comm comm);
int MPI_Waitall(int count, MPI_Request array_of_requests[],
                MPI_Status* array_of_statuses);
int MPI_Type_free(MPI_Datatype* type);
int MPI_Comm_free(MPI_Comm* comm);

#ifdef __cplusplus
}
#endif

#endif /* MPI_STUB_H */