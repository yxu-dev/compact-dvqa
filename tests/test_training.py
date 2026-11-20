"""Verify the loss and gradient semantics of the two training objectives."""
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compact_dvqa.training import masked_loss, training_inputs


class ObjectiveTests(unittest.TestCase):
    def test_sparse_mask_normalization_and_empty_mask(self):
        config = dict(objective='masked_cross_entropy', mask_id=7)
        target = torch.tensor([1, 0, 1, 1])
        logits = torch.zeros(4, 2, requires_grad=True)
        item = dict(mask=[False, True, False, False], rho=0.5)
        noisy, selected = next(training_inputs(target, item, config))
        self.assertEqual(noisy.tolist(), [1, 7, 1, 1])
        loss = masked_loss(logits, target, selected, item, config)
        torch.testing.assert_close(loss, torch.log(torch.tensor(2.)) / 2)
        loss.backward()
        self.assertEqual(logits.grad.abs().sum(1).nonzero().flatten().tolist(), [1])
        self.assertEqual(masked_loss(logits, target, ~torch.ones_like(selected), item, config).item(), 0)

    def test_cfd_active_block_and_correct_only_entropy(self):
        config = dict(objective='certainty_forcing_distillation', mask_id=7,
                      cfd=dict(block_size=2, entropy_weight=2., entropy_temperature=0.5))
        item = dict(block_index=1, mask=[True, False], complementary_mask=[False, True])
        target = torch.tensor([0, 1, 0, 1, 0, 1])
        a, b = training_inputs(target, item, config)
        self.assertEqual(a[0].tolist(), [0, 1, 7, 1, 7, 7])
        self.assertEqual(b[0].tolist(), [0, 1, 0, 7, 7, 7])
        logits = torch.tensor([[2., 1.]] * 6, requires_grad=True)
        logp = F.log_softmax(logits[2] / 0.5, dim=0)
        expected = -logits[2].log_softmax(0)[0] - 2 * (logp.exp() * logp).sum()
        torch.testing.assert_close(masked_loss(logits, target, a[1], item, config), expected)
        torch.testing.assert_close(masked_loss(logits, target, b[1], item, config),
                                   -logits[3].log_softmax(0)[1])
