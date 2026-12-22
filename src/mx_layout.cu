#include "mx_layout.cuh"
#include <string>

namespace fnx::mx {
namespace {
__global__ void pack(uint8_t* data, int nb) {
    extern __shared__ uint4 scratch[];
    const int n = rows * nb;
    uint8_t* dst = data + (size_t) blockIdx.x * 17 * n;
    auto* payload = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < 17 * n / 16; i += blockDim.x) scratch[i] = payload[i];
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const auto* src = reinterpret_cast<const uint8_t*>(scratch) + 17 * j;
        dst[n * 16 + scale(j / nb, j % nb, nb)] = src[0];
        uint4 v;
        memcpy(&v, src + 1, sizeof(v));
        payload[j] = v;
    }
}
}  // namespace

void pack_device(void* data, int nb, int count) {
    pack<<<count, 256, rows * nb * 17>>>(static_cast<uint8_t*>(data), nb);
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) throw std::runtime_error(std::string("MXFP4 layout: ") + cudaGetErrorString(status));
}
}  // namespace fnx::mx
