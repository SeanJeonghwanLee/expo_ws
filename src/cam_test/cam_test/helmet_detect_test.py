import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    QoSReliabilityPolicy,
    QoSHistoryPolicy,
    QoSDurabilityPolicy,
)

import cv2
import numpy as np

from sensor_msgs.msg import CompressedImage
from ultralytics import YOLO

from expo_interfaces.msg import Detection, DetectionArray
from vision_msgs.msg import BoundingBox2D


class HelmetDetectNode(Node):

    def __init__(self):
        super().__init__("helmet_detect_node")

        # -----------------------
        # Parameters
        # -----------------------
        self.declare_parameter(
            "model_path",
            "/home/unitree/expo_ws/src/cam_test/models/best_helmet.pt",
        )
        self.declare_parameter("confidence_threshold", 0.6)
        self.declare_parameter("image_topic", "/out/compressed")
        self.declare_parameter("publish_debug_image", True)

        model_path = (
            self.get_parameter("model_path")
            .get_parameter_value()
            .string_value
        )
        self.conf_threshold = (
            self.get_parameter("confidence_threshold")
            .get_parameter_value()
            .double_value
        )
        image_topic = (
            self.get_parameter("image_topic")
            .get_parameter_value()
            .string_value
        )
        self.publish_debug_image = (
            self.get_parameter("publish_debug_image")
            .get_parameter_value()
            .bool_value
        )

        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        # 색상 매핑
        self.color_map = {
            "helmet": (0, 255, 0),
            "no_helmet": (0, 0, 255),
        }
        self.default_color = (255, 255, 0)

        # -----------------------
        # YOLO 모델 로드
        # -----------------------
        self.get_logger().info(f"Loading YOLO model from {model_path}...")
        try:
            self.model = YOLO(model_path)
            self.class_names = self.model.names
            self.get_logger().info(f"Model classes: {self.class_names}")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            rclpy.shutdown()
            return

        # -----------------------
        # ROS I/O
        # -----------------------
        # 입력: 압축 이미지 구독
        self.subscription = self.create_subscription(
            CompressedImage,
            image_topic,
            self.image_callback,
            self.qos_profile,
        )

        # 출력: DetectionArray 퍼블리시
        self.detection_publisher = self.create_publisher(
            DetectionArray,
            "~/head_detections",
            10,
        )

        # 출력: 디버그 이미지를 CompressedImage로 퍼블리시
        if self.publish_debug_image:
            self.debug_image_publisher = self.create_publisher(
                CompressedImage,
                "~/head_debug_image",
                10,
            )

    def image_callback(self, msg: CompressedImage):
        self.get_logger().debug("Received compressed image frame.")

        # -----------------------
        # CompressedImage → OpenCV 이미지 디코딩
        # -----------------------
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            self.get_logger().error(f"Failed to decode compressed image: {e}")
            return

        # -----------------------
        # YOLO 추론
        # -----------------------
        results = self.model(
            cv_image,
            conf=self.conf_threshold,
            verbose=False,
        )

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

                # 디버그 이미지에 박스 그리기
                if self.publish_debug_image and debug_image is not None:
                    color = self.color_map.get(
                        class_name.lower(), self.default_color
                    )
                    cv2.rectangle(
                        debug_image,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        color,
                        2,
                    )
                    label = f"{class_name}: {detection_msg.confidence:.2f}"
                    cv2.putText(
                        debug_image,
                        label,
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        color,
                        2,
                    )

        # 감지 결과가 있을 때만 publish
        if len(detection_array_msg.detections) > 0:
            self.detection_publisher.publish(detection_array_msg)

        # -----------------------
        # 디버그 이미지: OpenCV → CompressedImage
        # -----------------------
        if self.publish_debug_image and debug_image is not None:
            try:
                success, encoded = cv2.imencode(".jpg", debug_image)
                if not success:
                    self.get_logger().error(
                        "Failed to encode debug image to JPEG"
                    )
                    return

                debug_img_msg = CompressedImage()
                debug_img_msg.header = msg.header
                debug_img_msg.format = "jpeg"
                debug_img_msg.data = encoded.tobytes()

                self.debug_image_publisher.publish(debug_img_msg)
            except Exception as e:
                self.get_logger().error(
                    f"Failed to publish debug image: {e}"
                )


def main(args=None):
    rclpy.init(args=args)
    node = HelmetDetectNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
