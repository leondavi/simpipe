/*
 * mri_q.cl -- Parboil MRI-Q: the Q matrix of non-Cartesian MRI image
 * reconstruction. For every voxel x, Q(x) = sum over the k-space samples k
 * of |phi(k)|^2 * exp(i 2 pi k . x): a compute-bound kernel of sine and
 * cosine evaluations (the GPU's SFU) with four voxels per work-item.
 *
 * From Parboil 2.5, benchmarks/mri-q/src/opencl/kernels.cl and macros.h.
 * (C) Copyright 2010 The Board of Trustees of the University of Illinois.
 * All Rights Reserved.
 * Redistributed under the University of Illinois/NCSA Open Source License
 * in LICENSE (this directory).
 *
 * Changes for simpipe:
 *   - Only the variant that Parboil builds (COARSE_GENERAL, NC = 4) is kept;
 *     the COARSE_SPEC variants are removed, and the constants of macros.h
 *     that the kernels use are defined here.
 *   - The parameters of ComputeQ_GPU are reordered, buffers first.
 *   The computation is unchanged.
 *
 * ComputePhiMag_GPU(phiR, phiI, phiMag, numK): phiMag[k] = |phi(k)|^2.
 *   Launch: 1-D, one work-item per sample, any WG size (Parboil uses 256).
 * ComputeQ_GPU(x, y, z, Qr, Qi, ck, numK, kGlobalIndex): x, y, z (f32, one
 *   per voxel), Qr, Qi (f32, accumulated: start them at 0), ck (f32, 4 per
 *   sample: Kx, Ky, Kz, PhiMag; at most 1024 samples per launch from
 *   kGlobalIndex on). Launch: 1-D, WG 64 (required), one work-item per four
 *   voxels: grid = voxels / 256 WGs. Larger sample sets take one launch per
 *   1024 samples.
 */

#define PI   3.1415926535897932384626433832795029f
#define PIx2 6.2831853071795864769252867665590058f

#define KERNEL_Q_THREADS_PER_BLOCK 256
#define KERNEL_Q_K_ELEMS_PER_GRID 1024

struct kValues {
  float Kx;
  float Ky;
  float Kz;
  float PhiMag;
};

#define NC  4

__kernel void
ComputePhiMag_GPU(__global float* phiR, __global float* phiI, __global float* phiMag, int numK) {
  int indexK = get_global_id(0);
  if (indexK < numK) {
    float real = phiR[indexK];
    float imag = phiI[indexK];
    phiMag[indexK] = real*real + imag*imag;
  }
}

__kernel void
ComputeQ_GPU(__global float* x, __global float* y, __global float* z,
	     __global float* Qr, __global float* Qi, __global struct kValues* ck,
	     int numK, int kGlobalIndex)
{
  float sX[NC];
  float sY[NC];
  float sZ[NC];
  float sQr[NC];
  float sQi[NC];

  #pragma unroll
  for (int tx = 0; tx < NC; tx++) {
    int xIndex = get_group_id(0)*KERNEL_Q_THREADS_PER_BLOCK + NC * get_local_id(0) + tx;

    sX[tx] = x[xIndex];
    sY[tx] = y[xIndex];
    sZ[tx] = z[xIndex];
    sQr[tx] = Qr[xIndex];
    sQi[tx] = Qi[xIndex];
  }

  // Loop over all elements of K in constant mem to compute a partial value
  // for X.
  int kIndex = 0;
  for (; (kIndex < KERNEL_Q_K_ELEMS_PER_GRID) && (kGlobalIndex < numK);
       kIndex ++, kGlobalIndex ++) {
    float kx = ck[kIndex].Kx;
    float ky = ck[kIndex].Ky;
    float kz = ck[kIndex].Kz;
    float pm = ck[kIndex].PhiMag;

    #pragma unroll
    for (int tx = 0; tx < NC; tx++) {
      float expArg = PIx2 *
                   (kx * sX[tx] +
                    ky * sY[tx] +
                    kz * sZ[tx]);
      sQr[tx] += pm * cos(expArg);
      sQi[tx] += pm * sin(expArg);
    }
  }

  #pragma unroll
  for (int tx = 0; tx < NC; tx++) {
    int xIndex = get_group_id(0)*KERNEL_Q_THREADS_PER_BLOCK + NC * get_local_id(0) + tx;
    Qr[xIndex] = sQr[tx];
    Qi[xIndex] = sQi[tx];
  }
}
