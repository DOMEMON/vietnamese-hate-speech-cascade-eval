import copy
import math
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from coral_pytorch.dataset import corn_label_from_logits
from torch import nn

from src.severity import (SeverityModel, denominator, group_denominator, joint_log_probabilities,
    master_config, objective, resolved, sample_order)


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(12,8)
        self.config = SimpleNamespace(hidden_size=8)

    def forward(self,input_ids,attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class SeverityTests(unittest.TestCase):
    def test_declared_scope(self):
        c=master_config()
        self.assertEqual(len(c["arms"])*len(c["seeds"]),6)
        self.assertEqual(resolved(c)["epochs"],5)
        self.assertEqual(resolved(c,True)["epochs"],1)
        self.assertEqual(resolved(c)["rdrop_alpha"],0.)

    def test_official_conditional_loss_matches_binary_definition(self):
        z=torch.tensor([[.1,.7],[.4,-.1],[-.2,.3]],requires_grad=True)
        y=torch.tensor([0,1,2])
        first=F.binary_cross_entropy_with_logits(z[:,0],(y>0).float(),reduction="sum")
        second=F.binary_cross_entropy_with_logits(z[1:,1],(y[1:]>1).float(),reduction="sum")
        actual=objective({"ordinal":z},y,"corn")
        self.assertTrue(torch.allclose(actual,(first+second)/5))
        actual.backward()
        self.assertEqual(float(z.grad[0,1]),0.)

    def test_all_clean_has_no_second_task_gradient(self):
        z=torch.randn(4,2,requires_grad=True)
        loss=objective({"ordinal":z},torch.zeros(4,dtype=torch.long),"corn")
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(z.grad[:,1].eq(0).all())

    def test_all_hate_and_extreme_logits_finite(self):
        z=torch.tensor([[-100.,100.],[100.,-100.]],requires_grad=True)
        loss=objective({"ordinal":z},torch.tensor([2,2]),"corn")
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_joint_probability_simplex(self):
        logp=joint_log_probabilities(torch.tensor([[-100.,100.],[100.,-100.],[0.,0.]]))
        self.assertTrue(torch.isfinite(logp).all())
        self.assertTrue(torch.allclose(logp.exp().sum(1),torch.ones(3),atol=1e-6))
        self.assertTrue(torch.allclose(logp[2].exp(),torch.tensor([.5,.25,.25])))

    def test_joint_argmax_is_not_silently_rank_decoder(self):
        z=torch.tensor([[math.log(.6/.4),0.]])
        self.assertEqual(int(joint_log_probabilities(z).argmax(1)),0)
        self.assertEqual(int(corn_label_from_logits(z)),1)

    def test_private_head_rng_unchanged_for_both_shapes(self):
        base={"dropout":.2,"gradient_checkpointing":False}
        torch.manual_seed(12)
        encoder=TinyEncoder()
        state=torch.get_rng_state().clone()
        flat=SeverityModel(base,"flat_ce",42,encoder=copy.deepcopy(encoder))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        corn=SeverityModel(base,"corn",42,encoder=copy.deepcopy(encoder))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertEqual(flat.classifier.out_features,3)
        self.assertEqual(corn.classifier.out_features,2)
        for a,b in zip(flat.encoder.parameters(),corn.encoder.parameters()):
            self.assertTrue(torch.equal(a,b))

    def test_repeat_head_same_seed(self):
        base={"dropout":.2,"gradient_checkpointing":False}
        a=SeverityModel(base,"corn",42,encoder=TinyEncoder())
        b=SeverityModel(base,"corn",42,encoder=TinyEncoder())
        self.assertTrue(torch.equal(a.classifier.weight,b.classifier.weight))

    def test_model_shapes_and_masked_pool(self):
        base={"dropout":0.,"gradient_checkpointing":False}
        model=SeverityModel(base,"corn",42,encoder=TinyEncoder())
        out=model(torch.tensor([[1,2,0]]),torch.tensor([[1,1,0]]))
        self.assertEqual(out["main"].shape,(1,3))
        self.assertEqual(out["ordinal"].shape,(1,2))
        self.assertAlmostEqual(float(out["main"].detach().exp().sum()),1.,places=6)

    def test_effective_denominator(self):
        y=torch.tensor([0,0,1,2,0])
        order=list(range(5))
        self.assertEqual(denominator(y,"flat_ce"),5)
        self.assertEqual(denominator(y,"corn"),7)
        self.assertEqual(group_denominator(y,order,1,2,2,"corn"),6)
        self.assertEqual(group_denominator(y,order,2,2,2,"corn"),1)

    def test_accumulated_corn_equals_effective_batch_gradient(self):
        torch.manual_seed(42)
        y=torch.tensor([0,0,0,1,2])
        full=torch.randn(5,2,requires_grad=True)
        reference=objective({"ordinal":full},y,"corn")
        reference.backward()
        partial=full.detach().clone().requires_grad_()
        for start in (0,2,4):
            stop=min(start+2,5)
            loss=objective({"ordinal":partial[start:stop]},y[start:stop],"corn")
            (loss*denominator(y[start:stop],"corn")/denominator(y,"corn")).backward()
        self.assertTrue(torch.allclose(full.grad,partial.grad,atol=1e-7))

    def test_ce_control_and_validation(self):
        logits=torch.randn(2,3,requires_grad=True)
        labels=torch.tensor([0,2])
        self.assertTrue(torch.equal(objective({"main":logits},labels,"flat_ce"),F.cross_entropy(logits,labels)))
        with self.assertRaises(ValueError):
            objective({"main":logits},torch.tensor([0,3]),"flat_ce")
        with self.assertRaises(ValueError):
            joint_log_probabilities(torch.ones(2,3))

    def test_sampler_independent_of_global_rng(self):
        a=sample_order(100,42,1)
        torch.rand(25)
        self.assertEqual(a,sample_order(100,42,1))
        self.assertNotEqual(a,sample_order(100,42,2))


if __name__=="__main__":
    unittest.main()
