"""Checkpoint deployment accepts walking curricula without weakening validation."""

import pytest

from social_rl.constraint_field import compile_zones
from social_rl.observation import ObservationConfig, RelativeEntity
from social_rl.ros_interface import EnvConfig


def test_deployment_accepts_walking_curriculum_and_preserves_runtime_settings():
    values = {
        'walking_routes': [[0.0, 0.0, 3.5, 0.0]],
        'walking_yaw_noise': 0.35,
        'walking_map': 'example/maps/train.yaml',
        'walking_path_clearance': 0.4,
        'walking_categories': [{'name': 'head_on', 'share': 1.0}],
        'walking_meet_time': [4.0, 8.0],
        'walking_robot_speed': 0.44,
        'walking_max_lead': 6.0,
        'walking_after_meet': 3.0,
        'walking_goal_clearance': 1.5,
        'walking_max_tries': 20,
        'goal_frame': 'odom',
        'people_topic': '/people',
        'max_linear_speed': 0.3,
        'velocity_smoothing_enabled': True,
        'max_linear_acceleration': 0.4,
    }
    runtime_values = {
        key: value for key, value in values.items()
        if not key.startswith('walking_')
    }

    assert EnvConfig.from_deployment_dict(values) == EnvConfig.from_dict(runtime_values)
    with pytest.raises(ValueError, match='unknown env keys'):
        EnvConfig.from_dict(values)


@pytest.mark.parametrize('key', ['walking_typo', 'max_linear_speeed'])
def test_deployment_rejects_unrecognized_keys(key):
    with pytest.raises(ValueError, match='unknown env keys'):
        EnvConfig.from_deployment_dict({key: 1.0})


def test_existing_checkpoint_configs_keep_the_same_defaults():
    assert EnvConfig.from_deployment_dict({}) == EnvConfig.from_dict({})


def test_deployment_reduces_walking_size_sensitivity_with_saved_gain():
    saved = {'constraint_field': {'d0': 0.8, 'speed_gain_k': 0.5}}
    training = ObservationConfig.from_dict(saved)
    deployment = ObservationConfig.from_deployment_dict(saved)
    assert deployment.grid_channels == training.grid_channels
    assert deployment.grid_size == training.grid_size
    assert deployment.constraint_field.d0 == training.constraint_field.d0
    assert saved['constraint_field']['speed_gain_k'] == 0.5

    def front_sigma(config, speed):
        person = RelativeEntity(
            x=1.0, y=0.0, vx=speed, scene_type='passing',
            track_id='one', scene_confidence=1.0)
        return compile_zones([person], config).zones[0].trajectory_of_zone[0].size[0]

    assert front_sigma(deployment.constraint_field, 0.0) == pytest.approx(0.8)
    for config, expected_growth in ((training, 0.25), (deployment, 0.1)):
        growth = (front_sigma(config.constraint_field, 1.0)
                  - front_sigma(config.constraint_field, 0.5))
        assert growth == pytest.approx(expected_growth)
