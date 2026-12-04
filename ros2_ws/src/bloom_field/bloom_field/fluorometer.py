# -*- coding: utf-8 -*-
"""fluorometer.py — hull-mounted in-situ fluorometer simulation (step 2.2).

Boat world pose comes from the world-level gz pose topic
(/world/<world>/dynamic_pose/info, whose FIRST entry is the model's world
pose) bridged to ROS by ros_gz_bridge (see the integration script / README:
the model-scoped /wamv/pose only carries static sensor-mount offsets!).

Publishes:
    /bloom/wamv/world_pose  geometry_msgs/PoseStamped   ground-truth pose
    /bloom/fluorometer      std_msgs/Float32            local concentration
    /bloom/fluorometer_grad std_msgs/Float32MultiArray  local gradient (x,y)
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32, Float32MultiArray
from tf2_msgs.msg import TFMessage

from bloom_interfaces.srv import BloomQuery

POSE_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)


class FluorometerSim(Node):

    def __init__(self):
        super().__init__('fluorometer_sim')
        self.declare_parameter('pose_topic', '/bloom/wamv/pose')
        self.cli = self.create_client(BloomQuery, '/bloom/query')
        self.pub = self.create_publisher(Float32, '/bloom/fluorometer', 10)
        self.pub_grad = self.create_publisher(Float32MultiArray,
                                              '/bloom/fluorometer_grad', 10)
        self.pub_pose = self.create_publisher(PoseStamped,
                                              '/bloom/wamv/world_pose', 10)
        topic = self.get_parameter('pose_topic').value
        self.sub = self.create_subscription(TFMessage, topic, self.on_pose, POSE_QOS)
        self.get_logger().info(f'fluorometer_sim ready on {topic}')

    def on_pose(self, msg):
        if not msg.transforms:
            return
        tf = msg.transforms[0]   # first entry = wamv model world pose
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        pose.pose.position.x = tf.transform.translation.x
        pose.pose.position.y = tf.transform.translation.y
        pose.pose.position.z = tf.transform.translation.z
        pose.pose.orientation.x = tf.transform.rotation.x
        pose.pose.orientation.y = tf.transform.rotation.y
        pose.pose.orientation.z = tf.transform.rotation.z
        pose.pose.orientation.w = tf.transform.rotation.w
        self.pub_pose.publish(pose)
        x = tf.transform.translation.x
        y = tf.transform.translation.y
        if not self.cli.service_is_ready():
            return
        fut = self.cli.call_async(BloomQuery.Request(x=x, y=y))
        fut.add_done_callback(self._on_result)

    def _on_result(self, fut):
        res = fut.result()
        if res is None or not res.in_water:
            return
        self.pub.publish(Float32(data=float(res.concentration)))
        self.pub_grad.publish(
            Float32MultiArray(data=[float(res.gradient[0]),
                                    float(res.gradient[1])]))


def main(args=None):
    rclpy.init(args=args)
    node = FluorometerSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
