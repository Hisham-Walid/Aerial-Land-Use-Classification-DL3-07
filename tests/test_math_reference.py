import unittest
from src.math_reference import (conv_parameters, conv_output_size, dense_parameters,
                                effective_kernel, scratch_parameter_total)


class TestCNNMath(unittest.TestCase):
    def test_parameter_total(self):
        self.assertEqual(scratch_parameter_total(), 25829)

    def test_convolution_parameters(self):
        self.assertEqual(conv_parameters(3, 3, 3, 16), 448)
        self.assertEqual(conv_parameters(3, 3, 16, 32), 4640)
        self.assertEqual(conv_parameters(3, 3, 32, 64), 18496)
        self.assertEqual(dense_parameters(64, 32), 2080)
        self.assertEqual(dense_parameters(32, 5), 165)

    def test_dilation(self):
        self.assertEqual(effective_kernel(3, 2), 5)
        self.assertEqual(conv_output_size(48, 3, dilation=2, padding='same'), 48)
        self.assertEqual(conv_output_size(48, 3, dilation=2, padding='explicit', pad_per_side=2), 48)
        self.assertEqual(conv_output_size(96, 3, padding='same'), 96)
        self.assertEqual(conv_output_size(96, 3, padding='valid'), 94)


if __name__ == '__main__':
    unittest.main()
