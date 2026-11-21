#ifndef LIDAR_LOCALIZATION_ODOM_TF_BRIDGE_MANAGER_HPP_
#define LIDAR_LOCALIZATION_ODOM_TF_BRIDGE_MANAGER_HPP_

#include <array>
#include <cstdint>
#include <optional>

namespace lidar_localization
{

// ROS-free 刚体数据: 四元数按 x/y/z/w 排列, 不携带预测或健康结论.
struct TfBridgeTransform
{
  std::array<double, 3> translation{};
  std::array<double, 4> rotation{};
};

// 单次 TF 输出: 数值保持最后接受的地图锚点, 时间只取真实里程计源戳.
struct TfBridgeSample
{
  TfBridgeTransform transform;
  std::int64_t stamp_ns{0};
};

// 管理桥接锚点、生命周期与源戳高水位; 调用方以短锁保护, 本类不访问 ROS/时钟/IO.
class OdomTfBridgeManager
{
public:
  // 校验源时效上限并清理旧代状态, 不隐式激活桥接.
  void configure(std::int64_t source_timeout_ns);
  // 停用时撤销锚点; 再激活不能恢复旧代地图关系.
  void set_active(bool active);
  void reset();
  // 只由已接受的配准或显式复位调用, 无效/回退锚点不改变当前状态.
  bool accept_anchor(const TfBridgeTransform & transform, std::int64_t stamp_ns);
  // 只在活动且真实odom源戳前进时返回输出, 不改锚点或生成健康证据.
  std::optional<TfBridgeSample> sample(
    std::int64_t odom_stamp_ns,
    std::int64_t now_ns,
    const TfBridgeTransform & odom_transform);

private:
  static bool valid_transform(const TfBridgeTransform & transform);
  std::int64_t source_timeout_ns_{500'000'000};
  bool active_{false};
  std::optional<TfBridgeSample> anchor_;
  std::int64_t last_source_stamp_ns_{0};
};

}  // namespace lidar_localization

#endif  // LIDAR_LOCALIZATION_ODOM_TF_BRIDGE_MANAGER_HPP_
