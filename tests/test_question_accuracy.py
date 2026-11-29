from itertools import permutations
from unittest import TestCase

import numpy as np
import torch

from trainer.question_accuracy import compute_question_accuracy


class QuestionAccuracyTest(TestCase):
    def test_accuracy_follows_the_question_through_every_row_permutation(self):
        row_ids = np.array([7, 7, 2, 2])
        rewards = torch.tensor([[0, 1], [1, 0], [0, 0], [0, 0]])
        expected_rows = torch.tensor([1., 1., 0., 0.])

        for order in permutations(range(len(row_ids))):
            with self.subTest(order=order):
                rows = list(order)
                ids, accuracy, group = compute_question_accuracy(row_ids[rows], rewards[rows])
                self.assertEqual(dict(zip(ids.tolist(), accuracy.tolist())), {7: 1., 2: 0.})
                torch.testing.assert_close(accuracy[group], expected_rows[rows])

    def test_repeated_question_uses_its_actual_response_count(self):
        row_ids = np.array([7, 2, 7, 7, 2, 7])
        rewards = torch.tensor([[1], [0], [0], [1], [1], [1]])

        ids, accuracy, group = compute_question_accuracy(row_ids, rewards)

        self.assertEqual(dict(zip(ids.tolist(), accuracy.tolist())), {7: 0.75, 2: 0.5})
        torch.testing.assert_close(
            accuracy[group], torch.tensor([0.75, 0.5, 0.75, 0.75, 0.5, 0.75])
        )
