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
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='physicalhai',
    maintainer_email='physicalhai@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            "cam_test=cam_test.cam_sub_test:main",
            "helmet_detect=cam_test.helmet_detect:main"
        ],
    },
)
