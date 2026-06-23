#!/usr/bin/env python3
import csv
import os
import rclpy
from rclpy.node import Node
from object_detection_msgs.msg import ObjectDetectionInfoArray, ObjectDetectionInfo
from std_msgs.msg import Header
import numpy as np


class ObjectPositionFilterNode(Node):
    """Weighted-average filter for static object positions.

    Accumulates detections per class weighted by YOLO confidence and
    publishes the running best-estimate position for each object.
    """

    def __init__(self):
        super().__init__("object_position_filter")

        self.create_subscription(
            ObjectDetectionInfoArray,
            "object_world_info",
            self._callback,
            10,
        )
        self.pub = self.create_publisher(
            ObjectDetectionInfoArray, "object_world_info_filtered", 10
        )

        self.declare_parameter("output_csv", "/a2_ros/detections.csv")

        # Per-class accumulators: {class_id: {"weight": float, "pos": np.array(3)}}
        self._accumulators = {}

    def _callback(self, msg: ObjectDetectionInfoArray):
        for det in msg.info:
            cid = det.class_id
            pos = np.array([det.position.x, det.position.y, det.position.z])
            w = float(det.confidence)

            if cid not in self._accumulators:
                self._accumulators[cid] = {"weight": 0.0, "pos": np.zeros(3)}

            self._accumulators[cid]["weight"] += w
            self._accumulators[cid]["pos"] += w * pos

        self._publish(msg.header)

    def _publish(self, header: Header):
        out = ObjectDetectionInfoArray()
        out.header = header

        for cid, acc in self._accumulators.items():
            avg_pos = acc["pos"] / acc["weight"]
            info = ObjectDetectionInfo()
            info.class_id = cid
            info.position.x = float(avg_pos[0])
            info.position.y = float(avg_pos[1])
            info.position.z = float(avg_pos[2])
            info.confidence = float(acc["weight"])  # total accumulated weight
            out.info.append(info)

        self.pub.publish(out)

    def _save_csv(self):
        if not self._accumulators:
            self.get_logger().info("No detections to save.")
            return
        path = self.get_parameter("output_csv").value
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["class_id", "x", "y", "z"])
            for cid, acc in self._accumulators.items():
                avg = acc["pos"] / acc["weight"]
                writer.writerow([cid, avg[0], avg[1], avg[2]])
        self.get_logger().info(f"Saved detections to {path}")


def main(args=None):
    rclpy.init(args=args)
    node = ObjectPositionFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._save_csv()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
