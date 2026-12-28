import os
from glob import glob

from setuptools import find_packages, setup

package_name = "uav_autonomy_ros2"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Jiang Yanjun",
    maintainer_email="24013481@mail.ecust.edu.cn",
    description="ROS 2 wrapper nodes for the uav_autonomy algorithm package",
    license="MIT",
    entry_points={
        "console_scripts": [
            "fusion_node = uav_autonomy_ros2.fusion_node:main",
            "coordinator_node = uav_autonomy_ros2.coordinator_node:main",
        ],
    },
)
