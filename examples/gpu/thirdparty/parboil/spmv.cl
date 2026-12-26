/***************************************************************************
 *cr
 *cr            (C) Copyright 2010 The Board of Trustees of the
 *cr                        University of Illinois
 *cr                         All Rights Reserved
 *cr
 ***************************************************************************/

/*
 * spmv.cl -- Parboil SPMV: sparse matrix-vector product y = A x with the
 * matrix in JDS (jagged diagonal storage) form, one work-item per row.
 *
 * From Parboil 2.5, benchmarks/spmv/src/opencl_base/kernel.cl.
 * Redistributed under the University of Illinois/NCSA Open Source License
 * in LICENSE (this directory).
 *
 * Changes for simpipe:
 *   - jds_ptr_int and sh_zcnt_int are `__global const int*` instead of
 *     `__constant int*` (simpipe's OpenCL subset has no constant-space
 *     kernel arguments).
 *   - The parameters are reordered, buffers first.
 *   The computation is unchanged.
 *
 * Parameters: dst_vector (f32, dim), d_data (f32, the padded jagged
 *   diagonals), d_index (int, the column of each d_data entry), d_perm (int,
 *   dim: the original row of each sorted row), x_vec (f32), jds_ptr_int
 *   (int: the start of each jagged diagonal in d_data), sh_zcnt_int (int,
 *   dim / 32: the non-zeros of each group of 32 sorted rows), dim (int).
 * Rows are sorted by their number of non-zeros, most first; every group of
 *   32 rows is padded to its longest row (padding entries are 0 at column 0).
 * Launch: 1-D, one work-item per row, any WG size; dim a multiple of 32.
 */

__kernel void spmv_jds_naive(__global float *dst_vector, __global float *d_data,
		       	     __global int *d_index, __global int *d_perm,
		             __global float *x_vec,
		             __global const int *jds_ptr_int,
		             __global const int *sh_zcnt_int,
		             const int dim)
{
  	int ix = get_global_id(0);

  	if (ix < dim) {
    		float sum = 0.0f;
    		// 32 is warp size
    		int bound=sh_zcnt_int[ix/32];

	    	for(int k=0;k<bound;k++)
    		{
      			int j = jds_ptr_int[k] + ix;
      			int in = d_index[j];

      			float d = d_data[j];
      			float t = x_vec[in];

      			sum += d*t;
    		}

    		dst_vector[d_perm[ix]] = sum;
  	}
}
