"""Regression coverage for list-only VLM output and state-token confidence."""

import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'social_vlm_interaction.py'
SPEC = importlib.util.spec_from_file_location('vlm_list_under_test', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class Logits(np.ndarray):
    """Provide the small tensor interface used by the confidence calculation."""

    def float(self):
        return self


class VlmListConfidenceTest(unittest.TestCase):
    def test_state_tokens_use_geometric_mean_and_preserve_leading_spaces(self):
        chunks = ['  [[', '"red", "', 'walk', 'ing', '"] , ["blue", "',
                  'wait', 'ing', '"]]']
        probabilities = [0.1, 0.1, 0.81, 1.0, 0.1, 0.25, 1.0, 0.1]
        scores = []
        for index, probability in enumerate(probabilities):
            values = np.full(len(chunks), (1.0 - probability) / (len(chunks) - 1))
            values[index] = probability
            with np.errstate(divide='ignore'):
                scores.append(np.log(values)[None, :].view(Logits))
        backend = SimpleNamespace(
            processor=SimpleNamespace(
                decode=lambda ids, **kwargs: ''.join(chunks[i] for i in ids)),
            torch=SimpleNamespace(logsumexp=lambda values, dim: np.logaddexp.reduce(values)),
        )
        result = MODULE.QwenLoraBackend._state_token_confidences(
            backend, np.arange(len(chunks)), scores, ''.join(chunks))
        self.assertEqual([state for state, _ in result], ['walking', 'waiting'])
        self.assertAlmostEqual(result[0][1], math.sqrt(0.81))
        self.assertAlmostEqual(result[1][1], math.sqrt(0.25))
        output = self.publish(''.join(chunks), result)
        self.assertAlmostEqual(output.states[0].confidence, 0.9, places=6)
        self.assertAlmostEqual(output.states[1].confidence, 0.5, places=6)

    def publish(self, response, confidences):
        published = []
        header = MODULE.VlmPersonStates().header
        node = SimpleNamespace(
            mock_vlm=False,
            states_pub=SimpleNamespace(publish=published.append),
            get_clock=lambda: SimpleNamespace(
                now=lambda: SimpleNamespace(to_msg=lambda: header.stamp)),
            get_logger=lambda: SimpleNamespace(info=lambda message: None),
            _parse_json_array=MODULE.SocialVlmInteraction._parse_json_array,
        )
        job = MODULE.SceneWork(
            images=[], observation_header=header,
            signature=(MODULE.TrackIdentity(1, 'person_1', 'red'),
                       MODULE.TrackIdentity(2, 'person_2', 'blue')))
        MODULE.SocialVlmInteraction.publish_state_result(
            node, job, response, confidences)
        return published[0]

    def test_list_confidences_reach_correct_person(self):
        response = '[["red", "walking"], ["blue", "waiting"]]'
        output = self.publish(response, [('walking', 0.9), ('waiting', 0.5)])
        self.assertEqual(output.raw_response, response)
        self.assertEqual([s.person_id for s in output.states], ['person_1', 'person_2'])
        self.assertEqual([s.state for s in output.states], ['walking', 'waiting'])
        self.assertAlmostEqual(output.states[0].confidence, 0.9, places=6)
        self.assertAlmostEqual(output.states[1].confidence, 0.5, places=6)

    def test_unsupported_output_is_unknown(self):
        for response in ('[{"color": "red", "state": "walking"}]',
                         '[["red", "walking", 0.9]]', 'invalid'):
            with self.subTest(response=response):
                output = self.publish(response, [('walking', 0.9)])
                self.assertTrue(all(s.state == 'unknown' for s in output.states))

    def test_missing_or_mismatched_score_does_not_invent_confidence(self):
        for confidences in ([], [('waiting', 0.9)]):
            output = self.publish('[["red", "walking"]]', confidences)
            self.assertEqual(output.states[0].state, 'walking')
            self.assertEqual(output.states[0].confidence, 0.0)


if __name__ == '__main__':
    unittest.main()
