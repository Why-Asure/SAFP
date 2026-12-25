"""Isolated adapter contract tests; mocked runner, not scientific predictions."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch, Mock
import tempfile
import unittest
import json
import sys
import numpy as np
from safp.design import DualSingleTaskPredictor, build_predictor, validate_pairs, validate_saturation, write_manifest


class DesignAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cls, self.reg = self.root/'cls', self.root/'reg'
        for path in [self.cls,self.reg]:
            (path/'best_model/tokenizer').mkdir(parents=True)
            for name in ['train_config.json','scalers.json','best_model/model.pt','best_model/tokenizer/vocab.txt']:
                (path/name).write_text(str(path.name)+name)
        self.pairs = self.root/'pairs.csv'
        self.pairs.write_text("pair_id,role,sequence,true_ap\nDemo,A,ACD,2\nDemo,B,ACE,1\n")

    def fake_modules(self):
        runner = ModuleType('safp.runner')
        runner.resolve_device = lambda device: device
        def load(path,device):
            task='classification' if path==self.cls else 'regression'
            return (task,None,None,None,{'task':task,'features':{'mode':'phys5'},
                    'training':{'cpu_threads':1}})
        runner.load_run=Mock(side_effect=load)
        runner._loader=lambda frame,*args: frame
        def predict(model,loader,frame,*args):
            result=frame.copy()
            result['prob_safp' if model=='classification' else 'predicted_ap']=[.2,.8] if model=='classification' else [1.2,2.0]
            return result,[]
        runner._predict=predict
        torch=ModuleType('torch')
        torch.set_num_threads=lambda n:None
        return runner,torch

    def test_two_models_loaded_once_and_task_order(self):
        runner,torch=self.fake_modules()
        with patch.dict(sys.modules,{'safp.runner':runner,'torch':torch}):
            p=DualSingleTaskPredictor(self.cls,self.reg,'cpu',2)
            for _ in range(2):
                result=p.predict(['ACD','ACE'])
                np.testing.assert_allclose(result['P_SA_mean'],[.2,.8])
                np.testing.assert_allclose(result['AP_mean'],[1.2,2.0])
            self.assertEqual(runner.load_run.call_count,2)
            with self.assertRaises(ValueError):
                p.predict(['AXD'])
            with self.assertRaises(ValueError):
                DualSingleTaskPredictor(self.reg,self.cls,'cpu',2)

    def test_mixed_modes_rejected(self):
        args=SimpleNamespace(classification_run=self.cls,regression_run=self.reg,
                             training_script='legacy.py',run_dirs=['old'])
        with self.assertRaises(ValueError):
            build_predictor(args,None)

    def test_manifest_and_pair_validation(self):
        self.assertEqual(len(validate_pairs(self.pairs, [1,2])),2)
        with self.assertRaises(ValueError):
            validate_pairs(self.pairs,[4])
        args=SimpleNamespace(pairs=str(self.pairs),saturation_dir=str(self.root),
                             allow_unverified_saturation=False)
        p=SimpleNamespace(provenance={'route':'independent_single_tasks','runs':{'a':'digest'}})
        write_manifest(self.root,args,p)
        self.assertTrue(validate_saturation(args,p))
        p.provenance['runs']['a']='changed'
        with self.assertRaises(ValueError):
            validate_saturation(args,p)

if __name__=='__main__':
    unittest.main()
