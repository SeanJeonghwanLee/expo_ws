import os
from ament_index_python.packages import get_package_share_directory, get_package_prefix
from launch import LaunchDescription
from launch.actions import ExecuteProcess

# --- 사용자 설정 (경로가 정확한지 확인) ---
PACKAGE_NAME = 'cam_test'
INTERFACE_PACKAGE_NAME = 'expo_interfaces' # 인터페이스 패키지 이름
PARAMS_FILE = 'head_gear_params.yaml'
NODE_EXECUTABLE = 'helmet_detect'
NODE_NAME = 'helmet_detect_node'

# venv 및 워크스페이스 경로
WS_ROOT = "/home/physicalhai/expo_ws"
VENV_PYTHON = os.path.join(WS_ROOT, "venv/bin/python3")

# ROS 2 시스템 설정
ROS_DISTRO = "foxy"
PYTHON_VERSION = "python3.8"
# -------------------------------------

def generate_launch_description():

    # 1. 파라미터 파일 경로 찾기
    config_dir = os.path.join(get_package_share_directory(PACKAGE_NAME), 'config')
    param_file = os.path.join(config_dir, PARAMS_FILE)

    # 2. 실행 스크립트의 실제 경로 찾기
    package_install_prefix = get_package_prefix(PACKAGE_NAME)
    executable_path = os.path.join(
        package_install_prefix,
        'lib',
        PACKAGE_NAME,
        NODE_EXECUTABLE
    )

    # 3. --- 이 부분이 수정되었습니다 (PYTHONPATH 재구성) ---
    
    # a. 시스템 ROS 2의 site-packages 경로
    ros_sys_path = f"/opt/ros/{ROS_DISTRO}/lib/{PYTHON_VERSION}/site-packages"

    # b. 워크스페이스 패키지들의 site-packages 경로를 직접 찾기
    cam_test_prefix = get_package_prefix(PACKAGE_NAME)
    cam_test_path = os.path.join(cam_test_prefix, 'lib', PYTHON_VERSION, 'site-packages')
    
    interfaces_prefix = get_package_prefix(INTERFACE_PACKAGE_NAME)
    interfaces_path = os.path.join(interfaces_prefix, 'lib', PYTHON_VERSION, 'site-packages')

    # c. 모든 경로를 ':'로 연결하여 PYTHONPATH 생성
    # (워크스페이스 경로가 ROS 시스템 경로보다 우선순위가 높아야 함)
    python_path = f"{cam_test_path}:{interfaces_path}:{ros_sys_path}"

    # d. 현재 환경 변수를 복사하고, PYTHONPATH만 덮어쓰기
    launch_env = os.environ.copy()
    launch_env['PYTHONPATH'] = python_path
    
    print(f"--- [DEBUG] Using PYTHONPATH: {python_path} ---")
    # ----------------------------------------------------

    # 4. ExecuteProcess 실행
    helmet_detect_process = ExecuteProcess(
        cmd=[
            VENV_PYTHON,
            '-u',
            executable_path,
            '--ros-args',
            '--params-file', param_file,
            '--remap', f'__node:={NODE_NAME}'
        ],
        name=NODE_NAME,
        output='screen',
        # 5. 재구성한 환경 변수(PYTHONPATH 포함)를 명시적으로 전달
        env=launch_env
    )

    return LaunchDescription([
        helmet_detect_process
    ])