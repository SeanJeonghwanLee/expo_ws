import rclpy


class Theater:
    def __init__(self):
        pass

    def get_frames(self, img_node, duration=1.0):
        "getting frames during target_time"
        end_time = time.time() + duration
        
        while time.time() < end_time:
            rclpy.spin_once(img_node)
            frame = img_node.get_color_frame()
            stamp = img_node.get_color_frame_stamp()
            if frame is not None:
                frames[stamp] = frame
            time.sleep(0.01)

        if not frames:
            print("No frames captured")

        return list(frames.values())


    def test(self, img_node):
        rclpy.spin_once(img_node)
        frames = self.get_frames(img_node)
        if not frames:
            return None, None
        