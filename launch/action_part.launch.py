from launch_ros.substitutions import FindPackageShare

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution, TextSubstitution, LaunchConfiguration
from launch.substitutions import ThisLaunchFileDir

from launch_ros.actions import Node

import math

use_sim_time = LaunchConfiguration('use_sim_time', default='true')
resolution = LaunchConfiguration('resolution', default='0.05')
publish_period_sec = LaunchConfiguration('publish_period_sec', default='1.0')

pi = math.pi

def generate_launch_description():
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([
                    FindPackageShare('isaacsim_map_merging'),
                    'launch',
                    'Lima_cartographer.launch.py'
                ])
            ),
        ),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([
                    FindPackageShare('isaacsim_map_merging'),
                    'launch',
                    'Alpha_cartographer.launch.py'
                ])
            ),
        ),
        # Map Merging
        Node(
            package='isaacsim_map_merging',
            executable='merge_map',
            output='screen',
            parameters=[{'use_sim_time': True}],
            remappings=[
                ("/map0", "/Lima/map"),
                # ("/map1", "/Alpha/map"),
                ("/map1", "/Alpha/map"),

                ("/scan0", "/Lima/scan"),
                ("/scan1", "/Alpha/scan"),
                ],
        ),
         Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_transform_publisher',
            output='screen',
            arguments=['0', '0', '0', '0', '0', '0', 'map', 'Merge_map']
        ),
        # Node(
        #     package='isaacsim_map_merging',
        #     executable='goal_publisher',
        #     parameters=[{'use_sim_time': True},
        #                 ],
        # ),

        Node(
            package='isaacsim_map_merging',
            executable='frontier_publisher',
            parameters=[{'use_sim_time': True}
                        
                        ],
        ),
        # Node(
        #     package='isaacsim_map_merging',
        #     namespace='Lima',
        #     executable='real_goal_publisher',
        #     parameters=[{'use_sim_time': True},
        #                 {'robot_frame': 'Lima_base_link'},
        #                 ],
        # ),
        # Node(
        #     package='isaacsim_map_merging',
        #     namespace='Alpha',
        #     executable='real_goal_publisher',
        #     parameters=[{'use_sim_time': True},
        #                 {'robot_frame': 'Alpha_base_link'},
        #                 ],
        # ),

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_transform_publisher',
            output='screen',
            arguments=['0', '0', '0', '0', '0', '0', 'map', 'Lima_map']
        ),

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_transform_publisher',
            output='screen',
            arguments=['1.0', '-2.0', '0', '0', '0', '0', 'map', 'Alpha_map']
        ),

    ])
