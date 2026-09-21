import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location('compare_depth', Path(__file__).with_name('compare_depth.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class DepthComparisonTests(unittest.TestCase):
    def test_positive_affine_recovered_despite_large_outliers(self):
        x = np.linspace(.5, 5, 10000)
        y = 2.5*x+.4
        y[::101] += 20
        fit = m.robust_affine(x, y)
        self.assertAlmostEqual(fit['a'], 2.5, places=3)
        self.assertAlmostEqual(fit['b'], .4, places=3)

    def test_negative_scale_refuses(self):
        x = np.linspace(.5, 5, 1024)
        with self.assertRaisesRegex(m.Refusal, 'nonpositive'):
            m.robust_affine(x, 8-x)

    def test_constant_and_nonfinite_refuse(self):
        with self.assertRaisesRegex(m.Refusal, 'degenerate'):
            m.robust_affine(np.ones(1024), np.linspace(1, 2, 1024))
        with self.assertRaisesRegex(m.Refusal, 'nonfinite'):
            m.robust_affine(np.full(1024, np.nan), np.linspace(1, 2, 1024))

    def test_holdout_is_disjoint_and_blocks_are_not_pixels(self):
        train, test = m.spatial_holdout((128, 128))
        self.assertFalse(np.any(train & test))
        self.assertTrue(np.all(train | test))
        self.assertTrue(np.all(test[:16, :16]))
        self.assertTrue(np.array_equal(test, m.spatial_holdout((128, 128))[1]))

    def test_heldout_does_not_change_fit(self):
        y, x = np.indices((128, 128))
        relative = (x+y+10).astype(np.float32)/30
        sensor = relative*1.8+.3
        train, test = m.spatial_holdout(sensor.shape)
        result, _ = m.evaluate_frame(relative, sensor)
        sensor[test] += 10
        wrong, _ = m.evaluate_frame(relative, sensor)
        self.assertAlmostEqual(result['fit']['a'], wrong['fit']['a'], places=7)
        self.assertGreater(wrong['heldout']['affineAligned']['rmseM'], 9)
        self.assertEqual(wrong['comparisonState'], 'measured')
        self.assertNotIn('agreementAccepted', wrong)
        self.assertEqual(sum(b['pixels'] for b in wrong['heldout']['bySensorZ']), wrong['heldout']['affineAligned']['pixels'])
        self.assertFalse(wrong['unobservedRegions']['evaluated'])

    def fixture(self, root):
        h = w = 128
        image = root/'images'/'0001.png'
        image.parent.mkdir()
        Image.new('RGB', (w, h), (80, 90, 100)).save(image)
        (root/'sensor-depth').mkdir()
        pred = root/'prediction'
        (pred/'raw').mkdir(parents=True)
        y, x = np.indices((h, w))
        raw = ((x+y+1)/40).astype(np.float32)
        sensor = raw*2+.5
        sensor.astype('<f4').tofile(root/'sensor-depth'/'0001.f32')
        np.save(pred/'raw'/'0001.npy', raw)
        timestamp = '1700000000333333333'
        frame = {'name': '0001.png', 'image': 'images/0001.png', 'sourceSha256': m.sha256_file(image),
                 'timestamp_ns': timestamp, 'color': {'timestampNs': timestamp},
                 'depth': {'timestampNs': timestamp, 'deltaNs': '0', 'deltaMs': 0},
                 'depthRegistered': True, 'sensorDepth': 'sensor-depth/0001.f32', 'sensorShape': [h, w]}
        sample = {'source': {'sha256': 'sample'}, 'registration': {'registered': True, 'clockDomain': 'Global Time', 'maxDeltaMs': 30}, 'frames': [frame]}
        prediction = {'name': '0001.png', 'sourceSha256': frame['sourceSha256'], 'rawDepthPath': 'raw/0001.npy', 'height': h, 'width': w}
        report = {'representation': 'depth', 'units': 'relative', 'frames': [prediction]}
        (root/'report.json').write_text(json.dumps(sample))
        (pred/'report.json').write_text(json.dumps(report))
        return sample, frame, prediction, pred

    def test_hash_registration_and_timestamp_guards(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sample, frame, prediction, pred = self.fixture(root)
            m.validate_pair(sample, frame, prediction, root, pred)
            prediction['sourceSha256'] = 'wrong'
            with self.assertRaisesRegex(m.Refusal, 'sourceSha256'):
                m.validate_pair(sample, frame, prediction, root, pred)
            prediction['sourceSha256'] = frame['sourceSha256']
            frame['timestamp_ns'] = '1700000000333333334'
            with self.assertRaisesRegex(m.Refusal, 'color timestamp'):
                m.validate_pair(sample, frame, prediction, root, pred)
            frame['timestamp_ns'] = frame['color']['timestampNs']
            frame['depth']['deltaNs'] = '1'
            with self.assertRaisesRegex(m.Refusal, 'timestamp registration'):
                m.validate_pair(sample, frame, prediction, root, pred)
            sample['registration']['registered'] = False
            with self.assertRaisesRegex(m.Refusal, 'registration'):
                m.validate_pair(sample, frame, prediction, root, pred)

    def test_end_to_end_report_and_contact_sheet_without_metric_promotion(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, _, pred = self.fixture(root)
            out = root/'comparison'
            report = m.compare(root/'report.json', pred, out)
            self.assertLess(report['aggregate']['rmseM'], 1e-5)
            self.assertFalse(report['metricScaleVerified'])
            self.assertIsNone(report['reconstructionImproved'])
            self.assertNotIn('acceptedFrames', report['aggregate'])
            self.assertEqual(sum(b['pixels'] for b in report['aggregate']['bySensorZ']), report['aggregate']['heldoutPixels'])
            with Image.open(out/'comparison.png') as im:
                self.assertEqual(im.width, 1400)
            self.assertFalse(any(p.name.endswith('.done') for p in out.rglob('*')))
            with self.assertRaisesRegex(m.Refusal, 'already exists'):
                m.compare(root/'report.json', pred, out)

    def test_failed_source_validation_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, _, pred = self.fixture(root)
            (root/'images'/'0001.png').write_bytes(b'changed')
            out = root/'comparison'
            with self.assertRaisesRegex(m.Refusal, 'sourceSha256'):
                m.compare(root/'report.json', pred, out)
            self.assertFalse(out.exists())
            self.assertFalse(list(root.glob('.comparison.part-*')))


if __name__ == '__main__':
    unittest.main()
