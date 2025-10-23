import time
import json
import signal
from collections import Counter

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np

from ultralytics import YOLO
import torch


class YoloImageSubscriber(Node):


    def __init__(self):
        super().__init__('yolo_image_subscriber')

        self.topic_sub = self.declare_parameter(
            'topic', '/camera/color/image_raw').value

        self.weights = self.declare_parameter('weights', '/path/to/your/best.pt').value
        self.conf = float(self.declare_parameter('conf', 0.25).value)
        self.iou = float(self.declare_parameter('iou', 0.45).value)
        self.imgsz = int(self.declare_parameter('imgsz', 640).value)

        best_effort = bool(self.declare_parameter('best_effort', True).value)
        qos_depth = int(self.declare_parameter('qos_depth', 5).value)


        self.publish_annotated = bool(self.declare_parameter('publish_annotated', True).value)
        self.topic_annotated = self.declare_parameter(
            'topic_annotated', '/yolo/annotated_image').value
        self.topic_dets = self.declare_parameter(
            'topic_detections', '/yolo/detections_json').value

        self.log_period = float(self.declare_parameter('log_period', 2.0).value)


        qos = QoSProfile(
            depth=max(1, qos_depth),
            reliability=(QoSReliabilityPolicy.BEST_EFFORT if best_effort
                         else QoSReliabilityPolicy.RELIABLE),
            history=QoSHistoryPolicy.KEEP_LAST,
        )

        self.get_logger().info(f'Loading YOLO weights: {self.weights}')
        self.model = YOLO(self.weights)
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')

        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        _ = self.model.predict(source=dummy, imgsz=self.imgsz,
                               conf=self.conf, iou=self.iou,
                               device=self.device, verbose=False)

        self.bridge = CvBridge()
        cv2.namedWindow('yolo_view', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('yolo_view', 960, 540)

        self.pub_dets = self.create_publisher(String, self.topic_dets, qos)
        self.pub_ann = None
        if self.publish_annotated:
            self.pub_ann = self.create_publisher(Image, self.topic_annotated, qos)

        self.get_logger().info(
            f"Subscribing: '{self.topic_sub}' | QoS="
            f"{'BestEffort' if best_effort else 'Reliable'}, depth={qos.depth}"
        )
        self.sub = self.create_subscription(Image, self.topic_sub, self.cb, qos)

        self.fps = 0.0
        self._last_t = None
        self._frames = 0
        self._det_counter = Counter()
        self._last_log_t = time.time()

        self._warned = False
        self.create_timer(3.0, self._watchdog)

    def _watchdog(self):
        if self._frames == 0 and not self._warned:
            self.get_logger().warn(
                "아직 프레임 수신 없음. 토픽명/네임스페이스, QoS(발행/구독 일치) 확인 필요."
            )
            self._warned = True

    def _tick_fps(self):
        now = time.time()
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps > 0 else (1.0 / dt)
        self._last_t = now

    def _maybe_log(self):
        now = time.time()
        if now - self._last_log_t >= self.log_period:
            if self._frames > 0:
                top = self._det_counter.most_common(5)
                summary = ', '.join([f'{k}:{v}' for k, v in top]) if top else 'no detections'
                self.get_logger().info(
                    f"[YOLO] fps={self.fps:.1f}, frames={self._frames}, top={summary}"
                )
            self._last_log_t = now

    def cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')


        results = self.model.predict(
            source=frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            device=self.device, verbose=False
        )
        r0 = results[0]

        dets = []
        names = self.model.names
        if r0.boxes is not None and len(r0.boxes) > 0:
            xyxy = r0.boxes.xyxy.cpu().numpy()
            conf = r0.boxes.conf.cpu().numpy()
            cls = r0.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
                name = names.get(k, str(k)) if isinstance(names, dict) else (
                    names[k] if k < len(names) else str(k))
                dets.append({
                    'cls': int(k),
                    'name': name,
                    'conf': float(c),
                    'bbox_xyxy': [float(x1), float(y1), float(x2), float(y2)],
                })
                self._det_counter[name] += 1

        msg_json = String()
        payload = {
            'stamp': {'sec': int(msg.header.stamp.sec), 'nanosec': int(msg.header.stamp.nanosec)},
            'frame_id': msg.header.frame_id,
            'detections': dets
        }
        msg_json.data = json.dumps(payload)
        self.pub_dets.publish(msg_json)


        annotated = r0.plot()
        cv2.putText(annotated, f'FPS: {self.fps:.1f}', (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        if self.pub_ann:
            img_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            img_msg.header = msg.header
            self.pub_ann.publish(img_msg)

        cv2.imshow('yolo_view', annotated)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            self.get_logger().info('Quit requested.')
            rclpy.shutdown()


        self._frames += 1
        self._tick_fps()
        self._maybe_log()


def main(args=None):
    signal.signal(signal.SIGINT, lambda *_: rclpy.shutdown())
    rclpy.init(args=args)
    node = YoloImageSubscriber()
    try:
        rclpy.spin(node)
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
