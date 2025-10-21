import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import cv2
from cv_bridge import CvBridge

class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('image_subscriber')
        self.img_sub = self.create_subscription(
            Image,
            '/camera/color/image_raw/compressed',
            self.listener_callback,
            10
        )
        self.br = CvBridge()
        self.get_logger().info("Node is on.")

    def listener_callback(self, msg):
        self.get_logger().info("Video Received")
        current_frame = self.br.imgmsg_to_cv2(msg, desired_encoding='bgr8')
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