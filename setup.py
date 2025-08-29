import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'isaacsim_map_merging'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.lua')),
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),

    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yk',
    maintainer_email='kkyyss426@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 'goal_publisher = isaacsim_map_merging.goal_publisher:main',
            'merge_map = isaacsim_map_merging.merge_map:main',
            'real_goal_publisher = isaacsim_map_merging.real_goal_publisher:main',
            'frontier_publisher = isaacsim_map_merging.frontier_publisher:main',
            # 'tf_broadcaster = isaacsim_map_merging.tf_broadcaster:main',
        ],
    },
)
