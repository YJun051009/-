import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    advanced = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ego_planner'), 'launch', 'advanced_param.launch.py')),
        launch_arguments={
            'drone_id': '0',
            'map_size_x_': '24.0',
            'map_size_y_': '12.0',
            'map_size_z_': '1.8',
            'odometry_topic': 'odom_enu',
            'cloud_topic': 'cloud_world',
            'obj_num_set': '0',
            'max_vel': '1.0',
            'max_acc': '3.0',
            'planning_horizon': '6.0',
            'use_distinctive_trajs': 'True',
            'flight_type': '2',
            'point_num': '1',
            'point0_x': '9.0',
            'point0_y': '0.0',
            'point0_z': '1.2',
        }.items())

    traj_server = Node(
        package='ego_planner',
        executable='traj_server',
        name='drone_0_traj_server',
        output='screen',
        remappings=[
            ('position_cmd', 'drone_0_planning/pos_cmd'),
            ('planning/bspline', 'drone_0_planning/bspline')
        ],
        parameters=[{'traj_server/time_forward': 1.0}])

    return LaunchDescription([advanced, traj_server])
