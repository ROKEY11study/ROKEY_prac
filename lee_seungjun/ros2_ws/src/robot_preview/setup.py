from glob import glob
from setuptools import find_packages, setup

name = "robot_preview"
setup(
    name=name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml"]),
        (f"share/{name}/launch", glob("launch/*.launch.py")),
        (f"share/{name}/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    entry_points={"console_scripts": [
        "posture_generator = robot_preview.generators:posture_main",
        "trajectory_generator = robot_preview.generators:trajectory_main",
        "trajectory_validator = robot_preview.generators:validator_main",
        "gazebo_replay = robot_preview.replay:main",
        "preview_controls = robot_preview.controls:main",
    ]},
)
