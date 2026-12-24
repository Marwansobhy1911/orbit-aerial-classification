"""Image and reload regression tests. Run from the existing ORBIT TensorFlow environment."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

dll_dir = Path(sys.executable).parent.parent / 'bin'
if os.name == 'nt' and dll_dir.is_dir():
    os.environ['PATH'] = str(dll_dir) + os.pathsep + os.environ['PATH']
    dll_handle = os.add_dll_directory(str(dll_dir))

from src import orbit_plan
from src.orbit_engine import CLASSES, Ensemble, ImageProblem, Network, prepare, tf


class ImageTests(unittest.TestCase):
    def test_transparent_png_is_not_a_scene(self):
        invisible = np.zeros((10, 10, 4), dtype=np.uint8)
        invisible[:, :, 0] = 255
        with self.assertRaisesRegex(ImageProblem, 'transparent'):
            prepare(tf.io.encode_png(invisible).numpy())

    def test_alpha_matches_visible_preview(self):
        pixels = np.array([[[240, 40, 80, 0], [255, 0, 0, 128]],
                           [[253, 244, 251, 255], [0, 255, 0, 255]]], dtype=np.uint8)
        image = prepare(tf.io.encode_png(pixels).numpy()).numpy()
        self.assertEqual(image.shape, (256, 256, 3))
        observed = image[[0, 0, -1, -1], [0, -1, 0, -1], :] * 255
        np.testing.assert_allclose(observed, [[7, 16, 28], [131, 8, 14], [253, 244, 251], [0, 255, 0]], atol=0.01)

    def test_gray_jpeg_matches_shared_pipeline(self):
        gray = np.full((256, 256, 1), 80, dtype=np.uint8)
        raw = tf.io.encode_jpeg(gray).numpy()
        expected = tf.cast(tf.io.decode_jpeg(raw, channels=3), tf.float32) / 255.
        np.testing.assert_array_equal(prepare(raw).numpy(), expected.numpy())

    def test_size_limits_checked_before_decode(self):
        for width, height, pattern in [(16385, 1, 'longest side'), (5001, 5000, 'megapixels')]:
            raw = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + width.to_bytes(4, 'big') + height.to_bytes(4, 'big')
            with self.assertRaisesRegex(ImageProblem, pattern):
                prepare(raw)


class StartupTests(unittest.TestCase):
    def test_graph_cache_rebinds_folds_and_rejects_damaged_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(orbit_plan, "CACHE", Path(tmp)):
            tiny = tf.keras.Sequential([
                tf.keras.layers.InputLayer(input_shape=(256, 256, 3)),
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(len(CLASSES), activation='softmax')
            ])
            with patch('src.orbit_engine.get_model', return_value=tiny):
                fresh = Network('test')
            batch = tf.ones((1, 256, 256, 3))
            params = (tf.zeros_like(tiny.weights[0]), tf.range(len(CLASSES), dtype=tf.float32))
            baseline = fresh.run(batch, params)
            orbit_plan.save('test', fresh)
            cached = Network('test')
            self.assertTrue(cached.cached)
            for values in [params, (params[0], -params[1]), params]:
                np.testing.assert_allclose(cached.run(batch, values), fresh.run(batch, values), atol=1e-6)
            np.testing.assert_allclose(cached.run(batch, params), baseline, atol=1e-6)
            with patch.object(orbit_plan, 'fingerprint', return_value=b'changed'):
                self.assertIsNone(orbit_plan.restore('test'))
            Path(tmp, 'test.plan').write_bytes(b'incomplete')
            self.assertIsNone(orbit_plan.restore('test'))

    def test_progress_counts_available_files_and_ends_on_a_partial_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            ensemble = Ensemble.__new__(Ensemble)
            ensemble.folder, ensemble.first_scan = Path(tmp), True
            ensemble.lock = threading.Lock()
            for path in ['vgg_fold0.weights.h5', 'resnet_fold2.weights.h5', 'unrelated.h5']:
                (ensemble.folder / path).touch()
            states = []
            def refresh(name, i, notify):
                if (ensemble.folder / f"{name}_fold{i}.weights.h5").is_file():
                    notify({}, True)
                return False
            with patch.object(ensemble, 'current', side_effect=dict), patch.object(ensemble, 'refresh', refresh):
                ensemble.sync(lambda s, busy: states.append((s.get('loading'), busy)))
                self.assertEqual(states, [
                    (dict(done=0, total=2, model='vgg'), True),
                    (dict(done=1, total=2, model='resnet'), True),
                    (None, False)])
                ensemble.sync(lambda s, busy: self.assertNotIn('loading', s))


class ReloadTests(unittest.TestCase):
    def test_temporary_access_failure_does_not_change_the_ensemble(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'resnet_fold0.weights.h5'
            ensemble = Ensemble.__new__(Ensemble)
            ensemble.folder = Path(tmp)
            weights = object()
            ensemble.nets = {'resnet': SimpleNamespace(folds={0: weights})}
            ensemble.seen = {path: (1, 2, 3, 4)}
            ensemble.errors, ensemble.retries = {}, {}
            ensemble.version = 21
            with patch('src.orbit_engine.signature', side_effect=PermissionError('locked')):
                with self.assertLogs(level='WARNING'):
                    ensemble.refresh('resnet', 0)
            self.assertIn(path.name, ensemble.errors)
            with patch('src.orbit_engine.signature', return_value=ensemble.seen[path]):
                ensemble.refresh('resnet', 0)
            self.assertEqual(ensemble.version, 21)
            self.assertFalse(ensemble.errors or ensemble.retries)
            self.assertIs(ensemble.nets['resnet'].folds[0], weights)


if __name__ == '__main__':
    unittest.main()
