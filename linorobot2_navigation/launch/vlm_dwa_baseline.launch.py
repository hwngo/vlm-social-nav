"""Run the real-robot VLM-DWA baseline without Constraint Field or RL."""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction,
                            IncludeLaunchDescription, LogInfo,
                            RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _deep_merge(base, overlay):
    """Merge nested ROS parameter dictionaries; overlay lists replace base lists."""
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _merged_nav_params():
    navigation_share = get_package_share_directory('linorobot2_navigation')
    base_path = os.path.join(navigation_share, 'config', 'nav_real.yaml')
    overlay_path = os.path.join(
        navigation_share, 'config', 'vlm_dwa_nav_sim.yaml')
    navigate_to_pose_bt = os.path.join(
        navigation_share, 'behavior_trees', 'vlm_dwa_navigate_to_pose.xml')
    navigate_through_poses_bt = os.path.join(
        navigation_share, 'behavior_trees', 'vlm_dwa_navigate_through_poses.xml')
    with open(base_path, encoding='utf-8') as base_file:
        parameters = yaml.safe_load(base_file) or {}
    with open(overlay_path, encoding='utf-8') as overlay_file:
        overlay = yaml.safe_load(overlay_file) or {}
    _deep_merge(parameters, overlay)
    # Keep baseline-only behavior trees separate from the shared VLM-RL tree.
    bt_parameters = parameters['bt_navigator']['ros__parameters']
    bt_parameters['default_nav_to_pose_bt_xml'] = navigate_to_pose_bt
    bt_parameters['default_nav_through_poses_bt_xml'] = navigate_through_poses_bt
    output = tempfile.NamedTemporaryFile(
        mode='w', prefix='vlm_dwa_nav_', suffix='.yaml', delete=False)
    yaml.safe_dump(parameters, output, sort_keys=False)
    output.close()
    return output.name


def generate_launch_description():
    perception_launch = PathJoinSubstitution([
        FindPackageShare('social_navigation'), 'launch',
        'social_bringup.launch.py'])
    nav2_bringup_share = get_package_share_directory('nav2_bringup')
    localization_launch = os.path.join(
        nav2_bringup_share, 'launch', 'localization_launch.py')
    navigation_launch = os.path.join(
        nav2_bringup_share, 'launch', 'navigation_launch.py')
    vlm_config = PathJoinSubstitution([
        FindPackageShare('social_perception'), 'config', 'vlm_dwa_vlm.yaml'])
    merged_nav_params = _merged_nav_params()
    navigation_share = get_package_share_directory('linorobot2_navigation')
    navigate_to_pose_bt = os.path.join(
        navigation_share, 'behavior_trees', 'vlm_dwa_navigate_to_pose.xml')
    navigate_through_poses_bt = os.path.join(
        navigation_share, 'behavior_trees', 'vlm_dwa_navigate_through_poses.xml')

    localization_readiness = Node(
        package='social_navigation',
        executable='vlm_dwa_readiness.py',
        name='vlm_dwa_localization_readiness',
        output='screen',
        parameters=[{
            'mode': 'localization',
            'timeout_s': 45.0,
            'max_age_s': 2.0,
            'required_samples': 3,
        }])

    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(localization_launch),
        launch_arguments={
            'map': LaunchConfiguration('map'),
            'use_sim_time': 'false',
            'params_file': merged_nav_params,
            'autostart': 'true',
            # Separate processes avoid a shared component executor retaining
            # stale TF callbacks while AMCL is still becoming ready.
            'use_composition': 'False',
        }.items())
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(navigation_launch),
        launch_arguments={
            'use_sim_time': 'false',
            'params_file': merged_nav_params,
            'autostart': 'true',
            'use_composition': 'False',
        }.items())
    # Commented out because WS1 runs the VLM/perception nodes separately.
    # perception = GroupAction(
    #     scoped=True,
    #     actions=[
    #         IncludeLaunchDescription(
    #             PythonLaunchDescriptionSource(perception_launch),
    #             launch_arguments={
    #                 'sim': 'false',
    #                 'vlm_interaction': 'true',
    #                 'vlm_interaction_config': vlm_config,
    #                 'yolo_model_path': LaunchConfiguration('yolo_model_path'),
    #                 'rviz': 'false',
    #             }.items()),
    #     ])
    replanner = Node(
        package='social_navigation',
        executable='vlm_dwa_replanner.py',
        name='vlm_dwa_replanner',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'goal_topic': LaunchConfiguration('goal_topic'),
            'people_topic': '/people/tracks',
            'vlm_topic': '/social_perception/vlm_person_states',
            'global_frame': 'map',
            'base_frame': 'base_footprint',
            # Tối thiểu cho không gian thực hẹp (robot_radius 0.26 m + inflation 0.35 m).
            'lateral_offset_m': 0.75,
            'longitudinal_offset_m': 0.45,
            'navigate_to_pose_bt': navigate_to_pose_bt,
            'navigate_through_poses_bt': navigate_through_poses_bt,
        }])
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('linorobot2_navigation'),
            'rviz', 'linorobot2_navigation.rviz'])],
        condition=IfCondition(LaunchConfiguration('rviz')),
        # Route the shared RViz PoseStamped tool to this pipeline's consumer.
        remappings=[('/goal_pose', LaunchConfiguration('goal_topic'))],
        parameters=[{'use_sim_time': False}])

    def after_localization_readiness(event, _context):
        if event.returncode != 0:
            return [
                LogInfo(msg=(
                    'Localization is not ready yet; keeping map, AMCL, and RViz '
                    'running. Nav2 and VLM-DWA replanner remain stopped.')),
            ]
        return [
            LogInfo(msg='Localization ready; starting Nav2 and VLM-DWA replanner.'),
            navigation,
            # perception,
            replanner,
        ]

    return LaunchDescription([
        DeclareLaunchArgument('map', description='Map YAML used by NavFn'),
        DeclareLaunchArgument(
            'goal_topic', default_value='/vlm_dwa/goal_pose',
            description='PoseStamped goal topic shared by RViz and the DWA replanner'),
        DeclareLaunchArgument(
            'yolo_model_path', default_value='',
            description='Optional local YOLO Pose checkpoint'),
        DeclareLaunchArgument(
            'rviz', default_value='false',
            description='Open the existing navigation RViz view'),
        RegisterEventHandler(OnProcessExit(
            target_action=localization_readiness,
            on_exit=after_localization_readiness)),
        localization,
        rviz,
        localization_readiness,
    ])
