// CUTLASS's persistent sm_90 tile scheduler with immerdink's tile order (host/k4_tile_order.hpp): the same static distribution of tiles over
// the persistent grid, but no tiles outside the matrix beyond the one row a 2 x 1 cluster adds to an odd number of tile rows. Selected by
// the tag ExactTiles as the fourth argument of cutlass::gemm::kernel::GemmUniversal (k4_hopper.cuh Variant). Written against CUTLASS v4.8.0:
// it hides every member of StaticPersistentTileScheduler that depends on the tile order; the rest is inherited.
#pragma once

#include "cutlass/gemm/kernel/tile_scheduler.hpp"

#include "host/k4_tile_order.hpp"

namespace imd::hopper {

struct ExactTiles {};

class ExactTileScheduler : public cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90 {
  using Base = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90;

 public:
  using BaseParams = typename Base::Params;
  using RasterOrder = typename Base::RasterOrder;
  using Arguments = typename Base::Arguments;  // max_swizzle_size = the widest strip
  using WorkTileInfo = typename Base::WorkTileInfo;
  // Set the base member by member (initialize does): `order` may lie in the base's tail padding, so copying a whole BaseParams over it could
  // overwrite it.
  struct Params : BaseParams {
    imd::detail::K4TileOrder order{};
  };

  template <class ProblemShapeMNKL, class TileShape, class ClusterShape>
  static Params to_underlying_arguments(ProblemShapeMNKL shape, TileShape tile, ClusterShape cluster, cutlass::KernelHardwareInfo const& hw,
                                        Arguments const& args, void* = nullptr, const uint32_t = 1, uint32_t = 1u) {
    static_assert(cute::size<1>(ClusterShape{}) == 1 && cute::size<2>(ClusterShape{}) == 1, "clusters of M x 1 blocks only");
    const dim3 blocks = Base::get_tiled_cta_shape_mnl(shape, tile, cluster);  // rounded up to whole clusters only
    Params p;
    p.initialize(blocks, cutlass::gemm::to_gemm_coord(cluster), hw, /*max_swizzle_size=*/1, args.raster_order);  // 1: no further rounding
    p.log_swizzle_size_ = BaseParams::get_log_swizzle_size(int(blocks.x), int(blocks.y), args.max_swizzle_size);
    const bool along_n = p.raster_order_ == RasterOrder::AlongN;
    p.order = imd::detail::k4_tile_order(along_n ? p.problem_tiles_m_ : p.problem_tiles_n_, along_n ? p.problem_tiles_n_ : p.problem_tiles_m_,
                                         1u << p.log_swizzle_size_);
    return p;
  }

  // The kernel passes the strip width back as max_swizzle_size; the grid is capped by the real number of tiles, so it is not used.
  template <class ProblemShapeMNKL, class TileShape, class ClusterShape>
  static dim3 get_grid_shape(Params const& p, ProblemShapeMNKL shape, TileShape tile, ClusterShape cluster, cutlass::KernelHardwareInfo hw,
                             Arguments args = Arguments{}) {
    args.max_swizzle_size = 1;
    return Base::get_grid_shape(static_cast<BaseParams const&>(p), shape, tile, cluster, hw, args);
  }

  CUTLASS_HOST_DEVICE ExactTileScheduler() {}

  CUTLASS_DEVICE explicit ExactTileScheduler(Params const& p) : Base(static_cast<BaseParams const&>(p)), order_(p.order) {
#if defined(__CUDA_ARCH__)
    // The blocks of a cluster get consecutive numbers: the grid is (cluster, clusters, 1) along N and (cluster * clusters, 1, 1) along M.
    idx_ = uint64_t(blockIdx.x) + uint64_t(blockIdx.y) * uint64_t(gridDim.x);
    grid_ = uint64_t(gridDim.x) * uint64_t(gridDim.y) * uint64_t(gridDim.z);
#endif
  }

  template <class ClusterShape>
  CUTLASS_DEVICE WorkTileInfo initial_work_tile_info(ClusterShape) { return get_current_work(); }

  CUTLASS_DEVICE WorkTileInfo get_current_work() const { return get_current_work_for_linear_idx(idx_); }
  CUTLASS_DEVICE WorkTileInfo get_current_work_for_linear_idx(uint64_t idx) const { return work_at(this->scheduler_params, order_, idx); }

  // The tile of block number idx of the launch. Host-callable for tests/test_hopper_partition.cu.
  CUTLASS_HOST_DEVICE static WorkTileInfo work_at(BaseParams const& p, imd::detail::K4TileOrder const& order, uint64_t idx) {
    if (idx >= p.blocks_per_problem_) return WorkTileInfo::invalid_work_tile();
    uint64_t batch, in_batch;
    p.divmod_batch_(batch, in_batch, idx);
    const uint32_t cluster_m = p.cluster_shape_m_, id = uint32_t(in_batch) / cluster_m, row = uint32_t(in_batch) - id * cluster_m;
    const imd::detail::K4ClusterAt c = imd::detail::k4_cluster_at(order, id);
    const bool along_n = p.raster_order_ == RasterOrder::AlongN;
    return {int32_t((along_n ? c.minor : c.major) * cluster_m + row), int32_t(along_n ? c.major : c.minor), int32_t(batch), true};
  }

  CUTLASS_DEVICE void advance_to_next_work(uint32_t count = 1) { idx_ += grid_ * uint64_t(count); }

  CUTLASS_DEVICE bool is_last_tile(WorkTileInfo&, uint32_t count = 1) const {
    return idx_ + grid_ * uint64_t(count) >= this->scheduler_params.blocks_per_problem_;
  }

  CUTLASS_DEVICE auto fetch_next_work(WorkTileInfo) {
    advance_to_next_work();
    return cute::make_tuple(get_current_work(), true);
  }
  template <class SchedulerPipeline, class SchedulerPipelineState>
  CUTLASS_DEVICE auto fetch_next_work(WorkTileInfo info, SchedulerPipeline&, SchedulerPipelineState) { return fetch_next_work(info); }

 private:
  imd::detail::K4TileOrder order_{};
  uint64_t idx_ = 0, grid_ = 0;
};

}  // namespace imd::hopper

namespace cutlass::gemm::kernel::detail {
template <class ArchTag, class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<imd::hopper::ExactTiles, ArchTag, TileShape, ClusterShape, SchedulerPipelineStageCount> {
  using Scheduler = imd::hopper::ExactTileScheduler;
};
}  // namespace cutlass::gemm::kernel::detail
