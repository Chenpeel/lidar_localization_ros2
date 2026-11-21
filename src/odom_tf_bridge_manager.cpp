#include "lidar_localization/odom_tf_bridge_manager.hpp"

#include <cmath>
#include <stdexcept>

namespace lidar_localization
{

void OdomTfBridgeManager::configure(std::int64_t source_timeout_ns)
{
  if (source_timeout_ns <= 0 || source_timeout_ns > 1'000'000'000) {
    throw std::invalid_argument("odom TF bridge source timeout must be in (0, 1] s");
  }
  source_timeout_ns_ = source_timeout_ns;
  active_ = false;
  reset();
}

void OdomTfBridgeManager::set_active(bool active)
{
  active_ = active;
  if (!active_) {
    reset();
  }
}

void OdomTfBridgeManager::reset()
{
  anchor_.reset();
  last_source_stamp_ns_ = 0;
}

bool OdomTfBridgeManager::valid_transform(const TfBridgeTransform & transform)
{
  for (const double value : transform.translation) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  double norm_squared = 0.0;
  for (const double value : transform.rotation) {
    if (!std::isfinite(value)) {
      return false;
    }
    norm_squared += value * value;
  }
  return std::isfinite(norm_squared) && std::abs(norm_squared - 1.0) <= 1.0e-3;
}

bool OdomTfBridgeManager::accept_anchor(
  const TfBridgeTransform & transform, std::int64_t stamp_ns)
{
  if (!active_ || stamp_ns <= 0 || !valid_transform(transform) ||
    (anchor_ && stamp_ns < anchor_->stamp_ns))
  {
    return false;
  }
  anchor_ = TfBridgeSample{transform, stamp_ns};
  return true;
}

std::optional<TfBridgeSample> OdomTfBridgeManager::sample(
  std::int64_t odom_stamp_ns,
  std::int64_t now_ns,
  const TfBridgeTransform & odom_transform)
{
  if (!active_ || !anchor_ || odom_stamp_ns <= 0 || now_ns < odom_stamp_ns ||
    odom_stamp_ns < anchor_->stamp_ns || odom_stamp_ns <= last_source_stamp_ns_ ||
    now_ns - odom_stamp_ns > source_timeout_ns_ || !valid_transform(odom_transform))
  {
    return std::nullopt;
  }
  // 不改锚点、不外推, 只承认这一拍实际前进且新鲜的里程计源戳.
  last_source_stamp_ns_ = odom_stamp_ns;
  return TfBridgeSample{anchor_->transform, odom_stamp_ns};
}

}  // namespace lidar_localization
