import unittest

import torch
from cgc import analytic_grad, forward, forward_s3, gd_step, mse_loss, project_s3
from cgc import ecsg_e0


class TestCheckedAPI(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(31)
        self.w = torch.randn(3, 4, dtype=torch.float64, generator=g) * 0.1
        self.x = torch.randn(5, 3, dtype=torch.float64, generator=g) * 0.1
        self.y = torch.randn(5, dtype=torch.float64, generator=g)

    def test_invalid_targets(self):
        bad_targets = [None, 0.0, self.y[0], self.y[:1], self.y[:, None],
                       self.y.float(), self.y * float('nan'),
                       self.y * float('inf'), torch.zeros(5, dtype=torch.float64, device='meta')]
        for y in bad_targets:
            for fn in (mse_loss, analytic_grad, lambda w, x, y: gd_step(w, x, y, 0.01)):
                with self.subTest(target=repr(y), fn=fn.__name__):
                    with self.assertRaises(ValueError):
                        fn(self.w, self.x, y)

    def test_empty_batch(self):
        x, y = self.x[:0], self.y[:0]
        for fn in (mse_loss, analytic_grad, lambda w, x, y: gd_step(w, x, y, 0.01)):
            with self.assertRaisesRegex(ValueError, 'NONEMPTY_TRAINING_BATCH'):
                fn(self.w, x, y)
        self.assertEqual(forward(self.w, x).shape, (0,))

    def test_packed_rank_and_length(self):
        mu, m, t = project_s3(self.w)
        for moments in ((mu, m[:, None], t), (mu, m, t[None, :]),
                        (mu, m[:-1], t), (None, m, t),
                        (mu[:0], m[:0], t[:0])):
            with self.assertRaises(ValueError):
                forward_s3(*moments, self.x)

    def test_valid_inputs_match_pinned_implementation(self):
        w = self.w.clone().requires_grad_()
        lr = torch.tensor(0.01, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.equal(mse_loss(w, self.x, self.y), ecsg_e0.mse_loss(w, self.x, self.y)))
        self.assertTrue(torch.equal(analytic_grad(w, self.x, self.y), ecsg_e0.analytic_grad(w, self.x, self.y)))
        self.assertTrue(torch.equal(forward_s3(*project_s3(w), self.x), ecsg_e0.forward_s3(*project_s3(w), self.x)))
        updated = gd_step(w, self.x, self.y, lr)
        expected = ecsg_e0.gd_step(w, self.x, self.y, lr)
        self.assertTrue(torch.equal(updated, expected))
        grads = torch.autograd.grad(mse_loss(updated, self.x, self.y), (w, lr))
        expected_grads = torch.autograd.grad(ecsg_e0.mse_loss(expected, self.x, self.y), (w, lr))
        for actual, reference in zip(grads, expected_grads):
            self.assertTrue(torch.equal(actual, reference))
