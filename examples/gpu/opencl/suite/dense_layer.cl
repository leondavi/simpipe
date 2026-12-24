// dense_layer.cl -- a fully connected layer with ReLU, forward and weight update.
//
// Weights are stored input-major, WT[i * n_out + o] is the weight from input i
// to output o, so neighbouring work-items (consecutive o) read neighbouring
// addresses in both kernels. X is batch x n_in, Y and dY are batch x n_out,
// all row-major.
//
// dense_forward: Y[s][o] = relu(bias[o] + sum_i X[s][i] * WT[i][o]),
//   accumulated from bias[o] with fma over i = 0 .. n_in - 1 in order;
//   relu(v) = v > 0 ? v : 0.
//   Launch: 2-D, global size covers n_out x batch, e.g. WG 16 x 4 and
//   grid = ceil(n_out / 16) x ceil(batch / 4).
//
// dense_update: one gradient-descent step for the weights and the bias.
//   delta[s][o] = dY[s][o] if Y[s][o] > 0, else 0       (ReLU derivative)
//   g = sum_s delta[s][o] * X[s][i]     (fma over s in order; X[s][n_in] = 1)
//   WT[i][o] = fma(-lr, g, WT[i][o]) for i < n_in, bias[o] the same for i = n_in.
//   Launch: 2-D, global size covers n_out x (n_in + 1), e.g. WG 16 x 4 and
//   grid = ceil(n_out / 16) x ceil((n_in + 1) / 4).
//
// Parameters: see the kernel signatures; lr is the learning rate.

__kernel void dense_forward(__global const float *X, __global const float *WT,
                            __global const float *bias, __global float *Y,
                            int n_in, int n_out, int batch) {
    int o = get_global_id(0);
    int s = get_global_id(1);
    if (o >= n_out || s >= batch)
        return;
    float acc = bias[o];
    for (int i = 0; i < n_in; i++)
        acc = fma(X[s * n_in + i], WT[i * n_out + o], acc);
    Y[s * n_out + o] = acc > 0.0f ? acc : 0.0f;
}

__kernel void dense_update(__global const float *X, __global const float *Y,
                           __global const float *dY, __global float *WT,
                           __global float *bias, int n_in, int n_out, int batch, float lr) {
    int o = get_global_id(0);
    int i = get_global_id(1);
    if (o >= n_out || i > n_in)
        return;
    float g = 0.0f;
    for (int s = 0; s < batch; s++) {
        float delta = Y[s * n_out + o] > 0.0f ? dY[s * n_out + o] : 0.0f;
        float xin = i < n_in ? X[s * n_in + i] : 1.0f;
        g = fma(delta, xin, g);
    }
    if (i < n_in)
        WT[i * n_out + o] = fma(-lr, g, WT[i * n_out + o]);
    else
        bias[o] = fma(-lr, g, bias[o]);
}
