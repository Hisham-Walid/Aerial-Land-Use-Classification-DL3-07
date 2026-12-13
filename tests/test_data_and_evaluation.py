import unittest
import numpy as np
from src.config import ASSIGNED_LABEL_IDS, SAMPLES_PER_CLASS
from src.data_preparation import validate_manifest, source_sha256
from src.evaluation import gaussian_blur_3x3, grayscale_to_rgb


class TestDataAndViews(unittest.TestCase):
    def make_rows(self):
        rows = []
        index = 0
        for mapped, original in enumerate(ASSIGNED_LABEL_IDS):
            for split, count in SAMPLES_PER_CLASS.items():
                for _ in range(count):
                    rows.append({'index': index, 'original_label': original,
                                 'label': mapped, 'split': split,
                                 'sha256': str(index)})
                    index += 1
        return rows

    def test_manifest_balanced(self):
        self.assertIsNone(validate_manifest(self.make_rows()))

    def test_manifest_rejects_leakage(self):
        rows = self.make_rows()
        rows[10]['sha256'] = rows[90]['sha256']
        with self.assertRaises(ValueError):
            validate_manifest(rows)

    def test_manifest_rejects_wrong_class(self):
        rows = self.make_rows()
        rows[0]['original_label'] = 14
        with self.assertRaises(ValueError):
            validate_manifest(rows)

    def test_hash_deterministic(self):
        x = np.zeros((10, 10, 3), dtype='uint8')
        self.assertEqual(source_sha256(x), source_sha256(x.copy()))
        x[0, 0, 0] = 1
        self.assertNotEqual(source_sha256(x), source_sha256(np.zeros_like(x)))

    def test_corruptions_keep_shapes_and_scale(self):
        x = np.full((3, 96, 96, 3), 123, dtype='float32')
        blur = gaussian_blur_3x3(x)
        gray = grayscale_to_rgb(x)
        self.assertEqual(blur.shape, x.shape)
        self.assertEqual(gray.shape, x.shape)
        self.assertTrue(np.allclose(blur, x, atol=0.001))
        self.assertTrue(np.allclose(gray, x, atol=0.001))


if __name__ == '__main__':
    unittest.main()
