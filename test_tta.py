"""Exercise the actual T-TA forward pass without a network connection."""
import tempfile
import unittest

import torch
from transformers import BertConfig, BertModel

from tta.modeling_tta import TTALMModel


class TTATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(39)
        self.config = BertConfig(vocab_size=32, hidden_size=12, intermediate_size=24,
                                 num_hidden_layers=2, num_attention_heads=3)
        self.model = TTALMModel(self.config).eval()
        self.ids = torch.tensor([[3, 4, 5], [2, 0, 0]])
        self.mask = self.ids.ne(0)

    def test_context_and_padding(self):
        result = self.model(self.ids, attention_mask=self.mask, output_attentions=True,
                            output_hidden_states=True, return_dict=True)
        self.assertEqual(result.logits.shape, (2, 3, 32))
        for state in result.hidden_states:
            self.assertEqual(state.shape, (2, 3, 12))
        for attention in result.attentions:
            self.assertFalse(attention.diagonal(dim1=-2, dim2=-1).any())
            self.assertFalse(attention[1].any())
        alternate = torch.tensor([[3, 7, 5], [8, 4, 3]])
        logits, hidden = self.model(alternate, attention_mask=self.mask, output_hidden_states=True)
        torch.testing.assert_close(result.logits[0, 1], logits[0, 1])
        torch.testing.assert_close(result.logits[1], logits[1])
        self.assertFalse(torch.allclose(result.logits[0, 0], logits[0, 0]))
        self.assertEqual(len(hidden), 3)

    def test_single_token_is_isolated(self):
        a = self.model(torch.tensor([[3]]))[0]
        b = self.model(torch.tensor([[4]]))[0]
        torch.testing.assert_close(a, b)

    def test_head_mask_and_input_embeddings(self):
        embeddings = self.model.tta.get_input_embeddings()(self.ids)
        for mask in (torch.tensor([0., 1., 1.]), torch.tensor([[0., 1., 1.]] * 2)):
            result = self.model(inputs_embeds=embeddings, head_mask=mask,
                                return_dict=True, output_attentions=True)
            for scores in result.attentions:
                self.assertFalse(scores[:, 0].any())
        with self.assertRaisesRegex(ValueError, "head_mask"):
            self.model(self.ids, head_mask=torch.ones(7))

    def test_backward_and_fully_ignored_batch(self):
        labels = self.ids.masked_fill(~self.mask, -100)
        loss, _ = self.model(self.ids, attention_mask=self.mask, labels=labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(self.model.tta.encoder.value.weight.grad.norm().item(), 0)
        ignored = self.model(self.ids, labels=torch.full_like(labels, -100))[0]
        self.assertEqual(ignored.item(), 0)

    def test_local_bert_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            source = BertModel(self.config)
            source.save_pretrained(directory)
            loaded = TTALMModel(directory).eval()
            torch.testing.assert_close(source.get_input_embeddings().weight,
                                       loaded.tta.get_input_embeddings().weight)
            self.assertTrue(torch.isfinite(loaded(self.ids)[0]).all())


if __name__ == "__main__":
    unittest.main()
