import gzip
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from mlp_model import ActionMLP,encode,dora_counts,predict_sample

ROOT=Path(__file__).resolve().parent


class MLPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT/'action_dataset/data/dev.jsonl.gz','rt',encoding='utf-8') as f:
            cls.sample=json.loads(next(f))

    def test_dora_cycles(self):
        from mlp_model import TILES
        d=dora_counts(['9m','9p','9s','N','C'])
        self.assertEqual({TILES[i] for i in np.flatnonzero(d)},{'1m','1p','1s','E','P'})

    def test_no_label_or_metadata_in_features(self):
        s=self.sample
        a,b=encode(s['x'],s['legal_actions'])
        altered=dict(s,y={'type':'anything'},y_index=999,game_id='future',label_event_index=999)
        c,d=encode(altered['x'],altered['legal_actions'])
        np.testing.assert_array_equal(a,c); np.testing.assert_array_equal(b,d)
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())

    def test_candidate_permutation_and_padding_mask(self):
        torch.manual_seed(0)
        s,a=encode(self.sample['x'],self.sample['legal_actions'])
        model=ActionMLP(len(s),a.shape[1]); model.eval()
        state=torch.from_numpy(s[None]); actions=torch.from_numpy(a[None])
        mask=torch.ones((1,len(a)),dtype=torch.bool)
        with torch.no_grad():
            original=model(state,actions,mask)
            reverse=model(state,actions.flip(1),mask).flip(1)
            torch.testing.assert_close(original,reverse)
            padded=torch.cat([actions,torch.ones((1,2,a.shape[1]))*1e3],1)
            pmask=torch.cat([mask,torch.zeros((1,2),dtype=torch.bool)],1)
            scores=model(state,padded,pmask)
            self.assertLess(int(scores.argmax(1)),len(a))
            torch.testing.assert_close(scores[:,:len(a)],original)

    def test_tiny_batch_can_be_fit(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        samples=[]
        with gzip.open(ROOT/'action_dataset/data/train.jsonl.gz','rt',encoding='utf-8') as f:
            for _ in range(12):samples.append(json.loads(next(f)))
        encoded=[encode(s['x'],s['legal_actions']) for s in samples]
        states=torch.from_numpy(np.stack([s for s,a in encoded])); max_c=max(len(a) for s,a in encoded)
        acts=torch.zeros((len(samples),max_c,encoded[0][1].shape[1])); mask=torch.zeros((len(samples),max_c),dtype=torch.bool)
        for i,(s,a) in enumerate(encoded): acts[i,:len(a)]=torch.from_numpy(a);mask[i,:len(a)]=True
        y=torch.tensor([s['y_index'] for s in samples]);model=ActionMLP(states.shape[1],acts.shape[2],64,0)
        opt=torch.optim.Adam(model.parameters(),lr=.01)
        for _ in range(180):
            opt.zero_grad();logits=model(states,acts,mask);loss=torch.nn.functional.cross_entropy(logits,y);loss.backward();opt.step()
        self.assertGreaterEqual(float((model(states,acts,mask).argmax(1)==y).float().mean()),.99)


if __name__=='__main__':unittest.main()
