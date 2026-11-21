#include "lidar_localization/odom_tf_bridge_manager.hpp"

#include <cassert>
#include <limits>

namespace ll = lidar_localization;

ll::TfBridgeTransform valid_transform()
{
  return {{1.0, 2.0, 3.0}, {0.0, 0.0, 0.0, 1.0}};
}

int main()
{
  // 没有活动生命周期或接受锚点时不得生成 TF.
  ll::OdomTfBridgeManager bridge;
  bridge.configure(500'000'000);
  assert(!bridge.sample(1'100'000'000, 1'200'000'000, valid_transform()));
  bridge.set_active(true);
  assert(!bridge.sample(1'100'000'000, 1'200'000'000, valid_transform()));
  assert(bridge.accept_anchor(valid_transform(), 1'000'000'000));

  // 输出只改变源戳, 不修改已接受的地图锚点数值.
  auto output = bridge.sample(1'100'000'000, 1'200'000'000, valid_transform());
  assert(output);
  assert(output->stamp_ns == 1'100'000'000);
  assert(output->transform.translation == valid_transform().translation);
  assert(output->transform.rotation == valid_transform().rotation);
  assert(!bridge.sample(1'100'000'000, 1'300'000'000, valid_transform()));
  assert(!bridge.sample(1'050'000'000, 1'300'000'000, valid_transform()));

  // 过期、未来、零戳、早于锚点和非法里程计均不刷新输出.
  assert(!bridge.sample(1'600'000'000, 2'100'000'001, valid_transform()));
  assert(!bridge.sample(2'200'000'001, 2'200'000'000, valid_transform()));
  assert(!bridge.sample(0, 2'200'000'000, valid_transform()));
  assert(!bridge.sample(900'000'000, 1'000'000'000, valid_transform()));
  auto invalid = valid_transform();
  invalid.rotation = {0.0, 0.0, 0.0, 0.0};
  assert(!bridge.sample(2'200'000'000, 2'200'000'000, invalid));
  invalid = valid_transform();
  invalid.translation[0] = std::numeric_limits<double>::quiet_NaN();
  assert(!bridge.accept_anchor(invalid, 2'000'000'000));
  output = bridge.sample(2'200'000'000, 2'200'000'000, valid_transform());
  assert(output && output->transform.translation[0] == 1.0);

  // 新接受锚点生效但不把源戳高水位归零, 不允许重复里程计续命.
  auto corrected = valid_transform();
  corrected.translation[0] = 4.0;
  assert(bridge.accept_anchor(corrected, 2'000'000'000));
  assert(!bridge.sample(2'200'000'000, 2'200'000'000, valid_transform()));
  output = bridge.sample(2'300'000'000, 2'400'000'000, valid_transform());
  assert(output && output->transform.translation[0] == 4.0);
  assert(!bridge.accept_anchor(valid_transform(), 1'000'000'000));

  // 复位与生命周期关闭均清除旧锚点, 不能在新代次自动恢复旧地图关系.
  bridge.reset();
  assert(!bridge.sample(3'000'000'000, 3'100'000'000, valid_transform()));
  assert(bridge.accept_anchor(valid_transform(), 3'000'000'000));
  bridge.set_active(false);
  bridge.set_active(true);
  assert(!bridge.sample(3'100'000'000, 3'200'000'000, valid_transform()));
  return 0;
}
