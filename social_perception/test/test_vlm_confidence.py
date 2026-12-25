"""Regression tests for confidence carried from walking VLM to social zones."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from builtin_interfaces.msg import Time
from std_msgs.msg import Header


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'social_vlm_interaction.py'
SPEC = importlib.util.spec_from_file_location('social_vlm_interaction', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class _CharacterProcessor:
    @staticmethod
    def decode(ids, **_kwargs):
        return ''.join(chr(token_id) for token_id in ids)


class VlmConfidenceTests(unittest.TestCase):
    def test_walking_pair_receives_generated_state_probability(self):
        response = '[["blue", "walking"], ["red", "waiting"]]'
        token_ids = torch.tensor([ord(character) for character in response])
        scores = []
        for token_id in token_ids:
            logits = torch.zeros((1, 128))
            logits[0, token_id] = 8.0
            scores.append(logits)

        backend = object.__new__(MODULE.QwenLoraBackend)
        backend.processor = _CharacterProcessor()
        backend.torch = torch
        confidences = backend._state_token_confidences(
            token_ids, scores, response)
        enriched = backend._add_confidences_to_response(
            response, confidences)

        self.assertEqual([state for state, _ in confidences],
                         ['walking', 'waiting'])
        result = json.loads(enriched)
        self.assertEqual([item[:2] for item in result],
                         [['blue', 'walking'], ['red', 'waiting']])
        self.assertTrue(all(0.95 < item[2] <= 1.0 for item in result))

    def test_walking_confidence_reaches_published_track_state(self):
        published = []
        node = SimpleNamespace(
            mock_vlm=False,
            states_pub=SimpleNamespace(publish=published.append),
            get_clock=lambda: SimpleNamespace(
                now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=12))),
            get_logger=lambda: SimpleNamespace(info=lambda _message: None),
            _parse_json_array=MODULE.SocialVlmInteraction._parse_json_array,
        )
        job = MODULE.SceneWork(
            images=[],
            signature=(MODULE.TrackIdentity(1, 'person_1', 'blue'),),
            observation_header=Header(),
        )

        MODULE.SocialVlmInteraction.publish_state_result(
            node, job, '[["blue", "walking", 0.97]]')

        self.assertEqual(len(published), 1)
        self.assertEqual(published[0].states[0].person_id, 'person_1')
        self.assertEqual(published[0].states[0].state, 'walking')
        self.assertAlmostEqual(published[0].states[0].confidence, 0.97)


if __name__ == '__main__':
    unittest.main()
