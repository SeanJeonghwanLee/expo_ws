import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

# Ultralytics YOLO 라이브러리
from ultralytics import YOLO

# 1단계에서 만든 커스텀 메시지 임포트
from expo_interfaces.msg import Detection, DetectionArray
from vision_msgs.msg import BoundingBox2D
from std_msgs.msg import Header


class HeadGearDetectorNode(Node):

    def __init__(self):
        super().__init__('helmet_detect_node')

        # 파라미터 선언
        self.declare_parameter('model_path', 'path/to/your/head_model.pt')
        self.declare_parameter('confidence_threshold', 0.6)
        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('publish_debug_image', True)

        # 파라미터 값 가져오기
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.publish_debug_image = self.get_parameter('publish_debug_image').get_parameter_value().bool_value
        
        # Jetson에서 실시간 영상 처리를 위한 QoS 설정 (중요!)
        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )

        # CV Bridge
        self.bridge = CvBridge()

        # 디버그 이미지용 색상 맵 (클래스 이름은 소문자로)
        # !! 모델이 출력하는 실제 클래스 이름에 맞춰 수정해야 합니다 !!
        self.color_map = {
            'helmet': (0, 255, 0),       # Green
            'no_helmet': (0, 0, 255),   # Red
            'head': (0, 0, 255),        # 'head'도 'no_helmet'과 동일하게 처리
            # (예시) 'person': (255, 0, 0) # Blue
        }
        self.default_color = (255, 255, 0) # Yellow (Unknown class)

        # YOLO 모델 로드 (TensorRT .engine 파일 사용 권장)
        self.get_logger().info(f"Loading YOLO model from {model_path}...")
        try:
            self.model = YOLO(model_path)
            self.class_names = self.model.names
            self.get_logger().info("Model loaded successfully.")
            self.get_logger().info(f"Model classes: {self.class_names}")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            rclpy.shutdown()
            return

        # Subscriber (Raw Image)
        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            self.qos_profile
        )

        # Publisher (DetectionArray) - 토픽 이름 변경
        self.detection_publisher = self.create_publisher(
            DetectionArray,
            '~/head_detections',  # /head_gear_detector_node/head_detections
            10
        )
        
        # Publisher (Debug Image - Optional)
        if self.publish_debug_image:
            self.debug_image_publisher = self.create_publisher(
                Image,
                '~/head_debug_image', # /head_gear_detector_node/head_debug_image
                self.qos_profile
            )

    def image_callback(self, msg: Image):
        self.get_logger().debug("Received image frame.")
        
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"CV Bridge error: {e}")
            return

        # --- YOLO 추론 ---
        results = self.model(cv_image, conf=self.conf_threshold, verbose=False)
        
        detection_array_msg = DetectionArray()
        detection_array_msg.header = msg.header

        debug_image = None
        if self.publish_debug_image:
            debug_image = cv_image.copy()

        # 결과 파싱
        if results and results[0].boxes:
            for box in results[0].boxes:
                # --- (수정됨) 헬멧 필터링 제거 ---
                # 모든 탐지 결과를 처리합니다.
                
                class_id = int(box.cls[0])
                class_name = self.class_names[class_id]
                
                # Detection 메시지 생성
                detection_msg = Detection()
                detection_msg.class_name = class_name
                detection_msg.confidence = float(box.conf[0])
                
                # Bounding Box (xyxy -> BoundingBox2D)
                bbox_xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = bbox_xyxy
                
                bbox_msg = BoundingBox2D()
                bbox_msg.center.position.x = (x1 + x2) / 2.0
                bbox_msg.center.position.y = (y1 + y2) / 2.0
                bbox_msg.size_x = x2 - x1
                bbox_msg.size_y = y2 - y1
                detection_msg.bbox = bbox_msg
                
                detection_array_msg.detections.append(detection_msg)

                # --- (수정됨) 디버그 이미지에 클래스별로 다른 색상으로 그리기 ---
                if self.publish_debug_image and debug_image is not None:
                    # 클래스 이름(소문자)에 따라 색상 가져오기
                    color = self.color_map.get(class_name.lower(), self.default_color)
                    
                    cv2.rectangle(debug_image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    label = f"{class_name}: {detection_msg.confidence:.2f}"
                    cv2.putText(debug_image, label, (int(x1), int(y1)-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # 탐지된 '머리'가 하나라도 있으면 발행
        if len(detection_array_msg.detections) > 0:
            self.detection_publisher.publish(detection_array_msg)
            self.get_logger().info(f"Published {len(detection_array_msg.detections)} head detections.")

        # 디버그 이미지 발행
        if self.publish_debug_image and debug_image is not None:
            try:
                debug_img_msg = self.bridge.cv2_to_imgmsg(debug_image, "bgr8")
                debug_img_msg.header = msg.header
                self.debug_image_publisher.publish(debug_img_msg)
            except Exception as e:
                self.get_logger().error(f"Failed to publish debug image: {e}")

def main(args=None):
    rclpy.init(args=args)
    # 노드 클래스 이름 수정
    node = HeadGearDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()