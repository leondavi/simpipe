/*
 * lud.cl -- Rodinia LUD: blocked LU decomposition (no pivoting) of a dense
 * matrix in place, with 16 x 16 blocks staged in local memory.
 *
 * From Rodinia 3.1, opencl/lud/ocl/lud_kernel.cl.
 * Copyright (c) 2008-2011 University of Virginia. All rights reserved.
 * Redistributed under the Rodinia license terms in LICENSE (this directory).
 *
 * Changes for simpipe:
 *   - The `__local float*` kernel arguments are local arrays declared in
 *     the kernels, sized by BLOCK_SIZE (16, the upstream default, defined
 *     here instead of on the compiler command line).
 *   The computation is unchanged.
 *
 * All three kernels take (m, matrix_dim, offset): m is the row-major
 *   matrix_dim x matrix_dim f32 matrix, overwritten with L (unit diagonal,
 *   below) and U (on and above the diagonal); matrix_dim is a multiple of 16.
 * For offset = 0, 16, 32, ... while offset < matrix_dim - 16, the host runs
 *   lud_diagonal (grid 1, WG 16): factors the diagonal block;
 *   lud_perimeter (grid n, WG 32): the blocks right of and below it;
 *   lud_internal (grid n x n, WG 16 x 16): updates the trailing matrix;
 *   with n = (matrix_dim - offset) / 16 - 1; then lud_diagonal once more for
 *   the last block.
 */

#define BLOCK_SIZE 16

__kernel void
lud_diagonal(__global float *m,
			 int   matrix_dim,
			 int   offset)
{
	__local float shadow[BLOCK_SIZE * BLOCK_SIZE];
	int i,j;
	int tx = get_local_id(0);

	int array_offset = offset*matrix_dim+offset;
	for(i=0; i < BLOCK_SIZE; i++){
		shadow[i * BLOCK_SIZE + tx]=m[array_offset + tx];
		array_offset += matrix_dim;
	}

	barrier(CLK_LOCAL_MEM_FENCE);

	for(i=0; i < BLOCK_SIZE-1; i++) {

    if (tx>i){
      for(j=0; j < i; j++)
        shadow[tx * BLOCK_SIZE + i] -= shadow[tx * BLOCK_SIZE + j] * shadow[j * BLOCK_SIZE + i];
		shadow[tx * BLOCK_SIZE + i] /= shadow[i * BLOCK_SIZE + i];
    }

	barrier(CLK_LOCAL_MEM_FENCE);
    if (tx>i){

      for(j=0; j < i+1; j++)
        shadow[(i+1) * BLOCK_SIZE + tx] -= shadow[(i+1) * BLOCK_SIZE + j]*shadow[j * BLOCK_SIZE + tx];
    }

	barrier(CLK_LOCAL_MEM_FENCE);
    }

    array_offset = (offset+1)*matrix_dim+offset;
    for(i=1; i < BLOCK_SIZE; i++){
      m[array_offset+tx]=shadow[i * BLOCK_SIZE + tx];
      array_offset += matrix_dim;
    }

}

__kernel void
lud_perimeter(__global float *m,
			  int matrix_dim,
			  int offset)
{
    __local float dia[BLOCK_SIZE * BLOCK_SIZE];
    __local float peri_row[BLOCK_SIZE * BLOCK_SIZE];
    __local float peri_col[BLOCK_SIZE * BLOCK_SIZE];
    int i,j, array_offset;
    int idx;

    int  bx = get_group_id(0);
    int  tx = get_local_id(0);

    if (tx < BLOCK_SIZE) {
      idx = tx;
      array_offset = offset*matrix_dim+offset;
      for (i=0; i < BLOCK_SIZE/2; i++){
      dia[i * BLOCK_SIZE + idx]=m[array_offset+idx];
      array_offset += matrix_dim;
      }

    array_offset = offset*matrix_dim+offset;
    for (i=0; i < BLOCK_SIZE; i++) {
      peri_row[i * BLOCK_SIZE+ idx]=m[array_offset+(bx+1)*BLOCK_SIZE+idx];
      array_offset += matrix_dim;
    }

    } else {
    idx = tx-BLOCK_SIZE;

    array_offset = (offset+BLOCK_SIZE/2)*matrix_dim+offset;
    for (i=BLOCK_SIZE/2; i < BLOCK_SIZE; i++){
      dia[i * BLOCK_SIZE + idx]=m[array_offset+idx];
      array_offset += matrix_dim;
    }

    array_offset = (offset+(bx+1)*BLOCK_SIZE)*matrix_dim+offset;
    for (i=0; i < BLOCK_SIZE; i++) {
      peri_col[i * BLOCK_SIZE + idx] = m[array_offset+idx];
      array_offset += matrix_dim;
    }

   }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tx < BLOCK_SIZE) { //peri-row
     idx=tx;
      for(i=1; i < BLOCK_SIZE; i++){
      for (j=0; j < i; j++)
        peri_row[i * BLOCK_SIZE + idx]-=dia[i * BLOCK_SIZE+ j]*peri_row[j * BLOCK_SIZE + idx];
    }
    } else { //peri-col
     idx=tx - BLOCK_SIZE;
     for(i=0; i < BLOCK_SIZE; i++){
      for(j=0; j < i; j++)
        peri_col[idx * BLOCK_SIZE + i]-=peri_col[idx * BLOCK_SIZE+ j]*dia[j * BLOCK_SIZE + i];
      peri_col[idx * BLOCK_SIZE + i] /= dia[i * BLOCK_SIZE+ i];
     }
   }

	barrier(CLK_LOCAL_MEM_FENCE);

  if (tx < BLOCK_SIZE) { //peri-row
    idx=tx;
    array_offset = (offset+1)*matrix_dim+offset;
    for(i=1; i < BLOCK_SIZE; i++){
      m[array_offset+(bx+1)*BLOCK_SIZE+idx] = peri_row[i*BLOCK_SIZE+idx];
      array_offset += matrix_dim;
    }
  } else { //peri-col
    idx=tx - BLOCK_SIZE;
    array_offset = (offset+(bx+1)*BLOCK_SIZE)*matrix_dim+offset;
    for(i=0; i < BLOCK_SIZE; i++){
      m[array_offset+idx] =  peri_col[i*BLOCK_SIZE+idx];
      array_offset += matrix_dim;
    }
  }

}

__kernel void
lud_internal(__global float *m,
			int matrix_dim,
			int offset)
{
  __local float peri_row[BLOCK_SIZE * BLOCK_SIZE];
  __local float peri_col[BLOCK_SIZE * BLOCK_SIZE];

  int  bx = get_group_id(0);
  int  by = get_group_id(1);

  int  tx = get_local_id(0);
  int  ty = get_local_id(1);

  int i;
  float sum;

  int global_row_id = offset + (by+1)*BLOCK_SIZE;
  int global_col_id = offset + (bx+1)*BLOCK_SIZE;

  peri_row[ty * BLOCK_SIZE + tx] = m[(offset+ty)*matrix_dim+global_col_id+tx];
  peri_col[ty * BLOCK_SIZE + tx] = m[(global_row_id+ty)*matrix_dim+offset+tx];

  barrier(CLK_LOCAL_MEM_FENCE);

  sum = 0;
  for (i=0; i < BLOCK_SIZE; i++)
    sum += peri_col[ty * BLOCK_SIZE + i] * peri_row[i * BLOCK_SIZE + tx];
  m[(global_row_id+ty)*matrix_dim+global_col_id+tx] -= sum;


}
