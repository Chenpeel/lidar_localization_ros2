// Multi-threaded BBS shard search sanity checks (本轮只写源码, 不构建不运行).
//
// 说明: bbs_parallel.hpp 采用 shard-local NMS + 一次全局 NMS 的两阶段合并,
// 对大 local_candidates 情况下严格高于 k-th 分数的候选与顺序搜索一致;
// 有限 shard 上限下仍存在链式抑制的近似边界. 本用例只断言:
//   1) num_threads <= 1 与顺序搜索逐字段一致;
//   2) 多线程结果按分数降序, 候选落在栅格/偏航范围内, 数量不超过 max_candidates;
//   3) local_candidates 取大值不会把候选数放大到超过 max_candidates.
// 不断言任意线程数/任意 shard 上限下与顺序搜索完全相同.

#include "lidar_localization/bbs_branch_and_bound.hpp"
#include "lidar_localization/bbs_parallel.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <string>
#include <vector>

#include "bbs_golden_fixtures.inc"

namespace bbs = lidar_localization::bbs;

namespace
{

bbs::Grid grid_from_string(int height, int width, const std::string & flat)
{
  bbs::Grid g(height, width);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      g.set(y, x, flat[static_cast<std::size_t>(y) * width + x] == '1' ? 1 : 0);
    }
  }
  return g;
}

void assert_same(const std::vector<bbs::BbsGridCandidate> & a,
                 const std::vector<bbs::BbsGridCandidate> & b)
{
  assert(a.size() == b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    assert(a[i].tx_cell == b[i].tx_cell);
    assert(a[i].ty_cell == b[i].ty_cell);
    assert(a[i].yaw_index == b[i].yaw_index);
    assert(a[i].hit_count == b[i].hit_count);
    assert(a[i].point_count == b[i].point_count);
    assert(std::abs(a[i].score - b[i].score) < 1e-12);
  }
}

void assert_sorted_and_bounded(const std::vector<bbs::BbsGridCandidate> & got,
                               const bbs::Grid & grid, int n_yaws, int max_candidates)
{
  assert(static_cast<int>(got.size()) <= max_candidates);
  for (std::size_t i = 0; i < got.size(); ++i) {
    const auto & c = got[i];
    assert(c.tx_cell >= 0 && c.tx_cell < grid.width);
    assert(c.ty_cell >= 0 && c.ty_cell < grid.height);
    assert(c.yaw_index >= 0 && c.yaw_index < n_yaws);
    if (i > 0) {
      assert(got[i - 1].score >= c.score);
    }
  }
}

void check_fixture(const GoldenFixture & gf)
{
  const bbs::Grid occ = grid_from_string(gf.height, gf.width, gf.occ);
  const auto sequential = bbs::branch_and_bound_candidates(
    occ, gf.scan, gf.resolution_m, gf.ares_rad, gf.depth, gf.max_c, gf.nms);

  const auto delegated = bbs::branch_and_bound_candidates_parallel(
    occ, gf.scan, gf.resolution_m, gf.ares_rad, gf.depth, gf.max_c, gf.nms,
    /*num_threads=*/1, /*local_candidates=*/0);
  assert_same(sequential, delegated);

  const int n_yaws =
    static_cast<int>(bbs::yaw_samples(gf.ares_rad).size());
  const auto parallel = bbs::branch_and_bound_candidates_parallel(
    occ, gf.scan, gf.resolution_m, gf.ares_rad, gf.depth, gf.max_c, gf.nms,
    /*num_threads=*/4, /*local_candidates=*/0);
  assert_sorted_and_bounded(parallel, occ, n_yaws, gf.max_c);
  assert(!parallel.empty());

  const auto wide = bbs::branch_and_bound_candidates_parallel(
    occ, gf.scan, gf.resolution_m, gf.ares_rad, gf.depth, gf.max_c, gf.nms,
    /*num_threads=*/4, /*local_candidates=*/10000);
  assert_sorted_and_bounded(wide, occ, n_yaws, gf.max_c);

  std::printf("  [%s] sequential==shard1; shard4 candidates ordered and bounded\n",
    gf.name);
}

}  // namespace

int main()
{
  const auto fixtures = golden_fixtures();
  assert(!fixtures.empty());
  for (const auto & gf : fixtures) {
    check_fixture(gf);
  }
  std::printf("parallel shard sanity passed on %zu fixtures\n", fixtures.size());
  return 0;
}
