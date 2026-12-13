"""The recursive training optimization must still implement ordinary per-head causal SDPA."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from looped.model import Decoder, short_causal_attention


class ShortRowsTests(unittest.TestCase):
    def test_reference_values_and_backward(self):
        torch.manual_seed(30)
        for t in range(3,13):
            a = torch.randn(7, t, 3, 9, 4, dtype=torch.float64, requires_grad=True)
            q,k,v = [p.transpose(1,2) for p in a.unbind(2)]
            out = short_causal_attention(q,k,v,.5,0.)
            expected = F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=.5)
            torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
            grad = torch.randn_like(out)
            actual = torch.autograd.grad(out,a,grad,retain_graph=True)[0]
            target = torch.autograd.grad(expected,a,grad)[0]
            torch.testing.assert_close(actual,target,rtol=1e-11,atol=1e-12)

    def test_dropout_is_after_softmax_for_each_head_and_example(self):
        torch.manual_seed(31)
        q,k,v = [torch.randn(3,7,5,4,dtype=torch.double) for _ in range(3)]
        rand = torch.get_rng_state()
        out = short_causal_attention(q,k,v,.5,.1)
        torch.set_rng_state(rand)
        mask = torch.ones(5,5,dtype=torch.bool).triu(1)
        prob = ((q@k.transpose(-2,-1))*.5).masked_fill(mask,float('-inf')).softmax(-1)
        torch.testing.assert_close(out,F.dropout(prob,.1,training=True)@v)

    def test_training_dispatch_only(self):
        torch.manual_seed(36)
        m=Decoder(7,30,width=16,heads=4,mlp=32,loops=4,tied=True,dropout=0.).double()
        ids=torch.randint(7,(9,6));ref=m(ids)
        m.blocks[0].attn.short_rows=True
        with patch('looped.model.short_causal_attention',wraps=short_causal_attention) as short:
            torch.testing.assert_close(m(ids), ref, rtol=1e-11, atol=1e-12)
            self.assertEqual(short.call_count,4)
            m(torch.randint(7,(4,17)))  # fully contracted T=15
            m.eval()
            torch.testing.assert_close(m(ids),ref,rtol=0.,atol=0.)
            self.assertEqual(short.call_count,4)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_bf16_vs_fp32_reference_on_gpu(self):
        torch.manual_seed(77)
        for t in (4,5,8,12):
            a = torch.randn(13,t,3,128,4,device='cuda',dtype=torch.bfloat16,requires_grad=True)
            q,k,v = [p.transpose(1,2) for p in a.unbind(2)]
            with torch.autocast('cuda',torch.bfloat16):
                actual=short_causal_attention(q,k,v,.5,0.)
            self.assertEqual(actual.dtype, torch.bfloat16)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                target=F.scaled_dot_product_attention(q.float(),k.float(),v.float(),is_causal=True,scale=.5)
            torch.testing.assert_close(actual.float(),target,rtol=.005,atol=3e-6)
            grad=torch.randn_like(actual)
            ga=torch.autograd.grad(actual,a,grad,retain_graph=True)[0].float()
            gt=torch.autograd.grad(target,a,grad.float())[0].float()
            self.assertTrue(torch.isfinite(ga).all())
            torch.testing.assert_close(ga,gt,rtol=.01,atol=1e-5)


if __name__=='__main__':
    unittest.main()
