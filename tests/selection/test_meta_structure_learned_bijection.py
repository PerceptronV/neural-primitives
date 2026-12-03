import torch
from torch import nn

from scripts.meta_structure_learned_bijection import BijectiveProducer, log_sinkhorn


def test_all_256_forward_messages_are_an_exact_permutation_and_inverse():
    torch.set_num_threads(1)
    p = BijectiveProducer(nn.Linear(1, 1))
    assert p.audit_permutation()["changed_message_ids"] == 0
    with torch.no_grad():
        p.assignment.copy_(torch.randn((256, 256), generator=torch.Generator().manual_seed(49)))
    p.refresh_mapping()
    report = p.audit_permutation()
    assert report["all256_outputs_unique"] and report["inverse_exact"]
    assert report["changed_message_ids"] > 0
    assert all(not v.requires_grad for v in p.base.parameters())


def test_surrogate_has_nonzero_finite_higher_order_gradient_without_soft_forward():
    torch.set_num_threads(1)
    p = BijectiveProducer(nn.Linear(1, 1))
    ids = torch.tensor([0, 1, 7])
    weights = torch.randn((3, 16), generator=torch.Generator().manual_seed(52))
    actual = p.from_ids(ids).values.flatten(1)
    hard = p.word_features[p.mapping[ids]]
    assert torch.equal(actual.detach(), hard)
    grad = torch.autograd.grad((actual * weights).sum(), p.assignment, create_graph=True)[0]
    soft = log_sinkhorn(p.assignment, 20, 1)[ids] @ p.word_features
    expected = torch.autograd.grad((soft * weights).sum(), p.assignment)[0]
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)
    assert torch.isfinite(grad).all() and grad.norm() > 0
    higher = torch.autograd.grad(grad.square().sum(), p.assignment)[0]
    assert torch.isfinite(higher).all() and higher.norm() > 0
    assert all(v.grad is None for v in p.base.parameters())


def test_cuda_radix_encoding_and_actual_forward_are_exact_when_available():
    if not torch.cuda.is_available():
        return
    from language_regularisation.common.interfaces import Program

    class HardSource(nn.Module):
        def forward(self, ids):
            return Program(
                torch.nn.functional.one_hot(ids, 4).float(), torch.ones_like(ids, dtype=torch.bool)
            )

    p = BijectiveProducer(HardSource()).cuda()
    words = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], device="cuda")
    assert torch.equal(p(words).values, torch.nn.functional.one_hot(words, 4).float())
    assert p.audit_permutation()["changed_message_ids"] == 0
