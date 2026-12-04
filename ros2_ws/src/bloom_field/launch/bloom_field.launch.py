# -*- coding: utf-8 -*-
"""Launch the bloom field node (optionally together with the fluorometer)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='bloom_field',
            executable='bloom_field_node',
            name='bloom_field',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        Node(
            package='bloom_field',
            executable='fluorometer_sim',
            name='fluorometer_sim',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
