"""Small independent checks for the observation experiment."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import inputs
import pilot


class TestInputs(unittest.TestCase):
    def test_views(self):
        obs = inputs.views()
        np.testing.assert_array_equal(inputs.index(pilot.ALL), np.arange(4096))
        for x in obs.values():
            self.assertEqual(len(np.unique(x, axis=0)), 4096)
            np.testing.assert_allclose(np.linalg.norm(x, axis=1), 2, atol=1e-6)
        np.testing.assert_array_equal(obs['banks'], pilot.features(pilot.ALL))
        self.assertFalse(np.array_equal(obs['text'], obs['reordered']))

    def test_baseline(self):
        seed = inputs.SEEDS[0]
        with tempfile.TemporaryDirectory() as tmp, patch.object(inputs, 'ROOT', Path(tmp)):
            inputs.run(seed, 'banks', inputs.views())
            with np.load(Path(tmp)/f'{seed}-banks.npz') as data:
                for key, array in pilot.train(seed).items():
                    np.testing.assert_array_equal(data[key], array)

    def test_report(self):
        data = json.loads(Path('inputs.json').read_text())
        self.assertEqual(len(data['rows']), 90)
        self.assertEqual(inputs.report(data['rows']), data['summary'])
        for row in data['rows']:
            for key in ('held', 'familiar', 'shuffle'):
                self.assertTrue(0 <= row[key+'_exact'] <= row[key] <= 1)


if __name__ == '__main__':
    unittest.main()
