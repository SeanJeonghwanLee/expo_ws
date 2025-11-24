import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from cv_bridge import CvBridge
import cv2

from sensor_msgs.msg import CompressedImage, Image
from ultralytics import YOLO

from expo_interfaces.msg import Detection, DetectionArray
from vision_msgs.msg import BoundingBox2D
from std_msgs.msg import Header

import numpy as np
import time

class HelmetDetectNode(Node):

    def __init__(self):
        super().__init__('helmet_detect_node')

        self.declare_parameter('model_path', '/home/unitree/yolo_models/medium_best.pt')
        self.declare_parameter('confidence_threshold', 0.6)

        self.declare_parameter('image_topic', '/out/compressed') 
        self.declare_parameter('publish_debug_image', True)

        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.publish_debug_image = self.get_parameter('publish_debug_image').get_parameter_value().bool_value

        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            durability=QoSDurabilityPolicy.VOLATILE
        )

        self.bridge = CvBridge()

        self.color_map = {
            'helmet': (0, 255, 0),
            'no_helmet': (0, 0, 255), 
        }
        self.default_color = (255, 255, 0)

        self.get_logger().info(f"Loading YOLO model from {model_path}...")
        try:
            self.model = YOLO(model_path)
            self.class_names = self.model.names
            self.get_logger().info(f"Model classes: {self.class_names}")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            rclpy.shutdown()
            return

        self.subscription = self.create_subscription(
            CompressedImage,
            '/out/compressed',
            self.image_callback,
            self.qos_profile
        )

        self.detection_publisher = self.create_publisher(
            DetectionArray,
            '~/head_detections',
            10
        )
        if self.publish_debug_image:
            self.debug_image_publisher = self.create_publisher(
                Image,
                '~/head_debug_image', 
                10
            )
        
        self.start_time = time.time()
        self.frame_cnt = 0
        self.latencies = []

    def image_callback(self, msg: CompressedImage):
        start = time.time()
        self.frame_cnt += 1

        self.get_logger().debug("Received compressed image frame.")
        
        try:
            # cv_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
            np_arr = np.frombuffer(msg.data, np.uint8)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            self.get_logger().error(f"CV Bridge error: {e}")
            return

        results = self.model(cv_image, conf=self.conf_threshold, verbose=False)
        detection_array_msg = DetectionArray()
        detection_array_msg.header = msg.header

        debug_image = None
        if self.publish_debug_image:
            debug_image = cv_image.copy()

        if results and results[0].boxes:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                class_name = self.class_names[class_id]
                
                detection_msg = Detection()
                detection_msg.class_name = class_name
                detection_msg.confidence = float(box.conf[0])
                
                bbox_xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = bbox_xyxy
                
                bbox_msg = BoundingBox2D()
                bbox_msg.center.x = (x1 + x2) / 2.0
                bbox_msg.center.y = (y1 + y2) / 2.0
                bbox_msg.size_x = float(x2 - x1)
                bbox_msg.size_y = float(y2 - y1)
                detection_msg.bbox = bbox_msg
                
                detection_array_msg.detections.append(detection_msg)

                if self.publish_debug_image and debug_image is not None:
                    color = self.color_map.get(class_name.lower(), self.default_color)
                    cv2.rectangle(debug_image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    label = f"{class_name}: {detection_msg.confidence:.2f}"
                    cv2.putText(debug_image, label, (int(x1), int(y1)-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        end = time.time()
        self.latencies.append(end-start)
        elapsed = end - self.start_time

        if len(detection_array_msg.detections) > 0:
            self.detection_publisher.publish(detection_array_msg)

        if self.publish_debug_image and debug_image is not None:
            try:
                debug_img_msg = self.bridge.cv2_to_imgmsg(debug_image, "bgr8")
                debug_img_msg.header = msg.header
                self.debug_image_publisher.publish(debug_img_msg)
            except Exception as e:
                self.get_logger().error(f"Failed to publish debug image: {e}")

        if elapsed >= 10:
            avg_fps = self.frame_cnt / elapsed
            avg_latency = np.mean(self.latencies)
            self.get_logger().info(f"AVG(30sec) fps : {avg_fps:.1f} | latency : {avg_latency*1000:.2f} ms")

            self.start_time = time.time()
            self.frame_cnt = 0
            self.latencies = []

def main(args=None):
    rclpy.init(args=args)
    node = HelmetDetectNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()