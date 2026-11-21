#include <lidar_localization/lidar_localization_component.hpp>

#include <cassert>

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  {
    rclcpp::NodeOptions options;
    options.parameter_overrides({
      rclcpp::Parameter("enable_map_odom_tf", true),
      rclcpp::Parameter("enable_odom_tf_bridge", true),
      rclcpp::Parameter("allow_runtime_map_switch", false)});
    PCLLocalization node(options);
    node.configure();
    node.activate();
    // 直接注入真实源戳形式的TF, 不执行任何运动或健康诊断回调.
    geometry_msgs::msg::TransformStamped odom;
    odom.header.frame_id = node.odom_frame_id_;
    odom.child_frame_id = node.base_frame_id_;
    odom.header.stamp = node.now();
    odom.transform.rotation.w = 1.0;
    assert(node.tfbuffer_.setTransform(odom, "fixture", false));
    auto anchor = odom;
    anchor.header.frame_id = node.global_frame_id_;
    anchor.child_frame_id = node.odom_frame_id_;
    anchor.transform.translation.x = 4.0;
    node.cacheMapToOdomBridgeAnchor(anchor);

    auto pose_before = node.current_pose_with_cov_stamped_ptr_;
    const auto path_count = node.path_ptr_->poses.size();
    node.timerPublishOdomTf();
    const auto stamp = PCLLocalization::tfBridgeStampNs(odom.header.stamp);
    assert(node.last_map_odom_broadcast_stamp_ns_ == stamp);
    assert(node.current_pose_with_cov_stamped_ptr_ == pose_before);
    assert(node.path_ptr_->poses.size() == path_count);
    assert(!node.has_last_good_map_to_odom_);
    // 同一里程计样本不得再次推进; 复位后没有新锚点也不得重发旧地图关系.
    node.timerPublishOdomTf();
    assert(node.last_map_odom_broadcast_stamp_ns_ == stamp);
    node.resetMapToOdomBridge();
    node.timerPublishOdomTf();
    assert(node.last_map_odom_broadcast_stamp_ns_ == 0);
    node.cacheMapToOdomBridgeAnchor(anchor);
    node.deactivate();
    node.timerPublishOdomTf();
    assert(node.last_map_odom_broadcast_stamp_ns_ == 0);
    node.cleanup();
  }
  rclcpp::shutdown();
  return 0;
}
