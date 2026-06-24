#!/usr/bin/env python3
"""Relay per-frame map detections without persistence or spatial filtering."""

import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

from object_detection_msgs.msg import ObjectDetectionInfoArray


class ObjectMapperNode(Node):
    def __init__(self):
        super().__init__("object_mapper")
        self.declare_parameters(
            namespace="",
            parameters=[
                ("input_topic", "detection_info_map"),
                ("output_topic", "object_map"),
                ("marker_topic", "object_map_markers"),
            ],
        )

        self.map_pub = self.create_publisher(
            ObjectDetectionInfoArray,
            self.get_parameter("output_topic").value,
            10,
        )
        self.marker_pub = self.create_publisher(
            MarkerArray,
            self.get_parameter("marker_topic").value,
            10,
        )
        self.subscription = self.create_subscription(
            ObjectDetectionInfoArray,
            self.get_parameter("input_topic").value,
            self.detection_callback,
            10,
        )
        self.get_logger().info(
            "Object mapper is relaying unfiltered per-frame map detections"
        )

    def detection_callback(self, msg: ObjectDetectionInfoArray) -> None:
        self.map_pub.publish(msg)

        markers = MarkerArray()
        clear = Marker()
        clear.header = msg.header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        for index, info in enumerate(msg.info):
            sphere = Marker()
            sphere.header = msg.header
            sphere.ns = "mapped_objects"
            sphere.id = index * 2
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position = info.position
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.25
            sphere.color.r = 0.1
            sphere.color.g = 0.9
            sphere.color.b = 0.2
            sphere.color.a = 1.0
            markers.markers.append(sphere)

            label = Marker()
            label.header = msg.header
            label.ns = "mapped_object_labels"
            label.id = index * 2 + 1
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = info.position.x
            label.pose.position.y = info.position.y
            label.pose.position.z = info.position.z + 0.25
            label.pose.orientation.w = 1.0
            label.scale.z = 0.18
            label.color.r = label.color.g = label.color.b = 1.0
            label.color.a = 1.0
            label.text = f"{info.class_id}_{info.id}"
            markers.markers.append(label)

        self.marker_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectMapperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
