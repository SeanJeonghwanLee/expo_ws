import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from sensor_msgs.msg import CompressedImage
import numpy as np
import cv2
from cv_bridge import CvBridge

class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('image_subscriber')
        qos = QoSProfile(
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
        )
        
        self.img_sub = self.create_subscription(
            CompressedImage,
            '/camera/color/image_raw/compressed',
            self.listener_callback,
            qos
        )
        self.br = CvBridge()
        self.get_logger().info("Node is on.")

    def listener_callback(self, msg):
        self.get_logger().info("Video Received")
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        current_frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        cv2.imshow("camera", current_frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = ImageSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()