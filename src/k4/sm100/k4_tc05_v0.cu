// B200 tcgen05 K4 variant 0 (host/k4_tc05.hpp): CTA tile 128 x 256 x 128, tcgen05.mma cta_group::1, cluster 1 x 1. See k4_tc05_impl.cuh.
#define IMD_K4C_NAME v0
#define IMD_K4C_TILE cute::Shape<cute::Int<128>, cute::Int<256>, cute::Int<128>>
#define IMD_K4C_CLUSTER cute::Shape<cute::Int<1>, cute::Int<1>, cute::Int<1>>
#define IMD_K4C_SCHED cutlass::gemm::KernelTmaWarpSpecialized1SmSm100
#include "k4/sm100/k4_tc05_impl.cuh"
