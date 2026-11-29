import numpy as np
import torch


def compute_question_accuracy(
    row_question_ids: np.ndarray, reward_tensor: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return question IDs, their accuracies, and the group index of each response."""
    question_ids, row_to_question, counts = torch.unique(
        torch.as_tensor(row_question_ids, device=reward_tensor.device),
        return_inverse=True,
        return_counts=True,
    )
    correct = (reward_tensor.sum(dim=-1) == 1).float()
    num_correct = correct.new_zeros(question_ids.numel())
    num_correct.scatter_add_(0, row_to_question, correct)
    return question_ids, num_correct / counts, row_to_question
