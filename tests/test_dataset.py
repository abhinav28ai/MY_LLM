
import unittest
import torch

from src.dataset import NextTokenDataset


class TestNextTokenDataset(unittest.TestCase):

    def setUp(self):
        self.token_ids = [10, 20, 30, 40, 50, 60]
        self.block_size = 3
        self.dataset = NextTokenDataset(
            self.token_ids,
            self.block_size
        )

    def test_dataset_length(self):
        self.assertEqual(len(self.dataset), 3)

    def test_input_sequence(self):
        x, y = self.dataset[0]

        self.assertTrue(
            torch.equal(x, torch.tensor([10, 20, 30]))
        )

    def test_target_sequence(self):
        x, y = self.dataset[0]

        self.assertTrue(
            torch.equal(y, torch.tensor([20, 30, 40]))
        )

    def test_next_token_shift(self):
        x, y = self.dataset[1]

        self.assertTrue(
            torch.equal(x, torch.tensor([20, 30, 40]))
        )

        self.assertTrue(
            torch.equal(y, torch.tensor([30, 40, 50]))
        )

    def test_tensor_shape_and_dtype(self):
        x, y = self.dataset[0]

        self.assertEqual(x.shape, (3,))
        self.assertEqual(y.shape, (3,))
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)


if __name__ == "__main__":
    unittest.main()
