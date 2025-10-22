import os
from glob import glob
from setuptools import setup

package_name = 'cam_test'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        (os.path.join('share', package_name, 'launch'), 
            glob(os.path.join('launch', '*.launch.py'))),

        (os.path.join('share', package_name, 'config'), 
            glob(os.path.join('config', '*.yaml'))),
    ],
    # ----------------------------------------

    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='physicalhai',
    maintainer_email='user@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    
    # 이 부분은 이전에 수정했던 entry_points 입니다.
    entry_points={
        'console_scripts': [
            'cam_test = cam_test.cam_test_node:main',
            'cam_sub = cam_test.cam_sub_node:main',
            'helmet_detect = cam_test.helmet_detect_node:main',
        ],
    },
)