import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    config_dir = os.path.join(get_package_share_directory('cam_test'), 'config')
    param_file = os.path.join(config_dir, 'head_gear_params.yaml')

    return LaunchDescription([
        Node(
            package='cam_test',
            executable='helmet_detect',
            name='helmet_detect_node',
            output='screen',
            parameters=[param_file]
        ),
    ])