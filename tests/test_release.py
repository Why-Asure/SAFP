"""Synthetic fixtures only. No model is trained or loaded."""
import json
import tempfile
import unittest
from pathlib import Path
from tools.audit import check, sha
from verify_metrics import verify

class ReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = d = Path(tmp.name)
        (d/'best_model/tokenizer').mkdir(parents=True)
        (d/'best_model/tokenizer/test.txt').write_text('stub')
        model = d/'best_model/model.pt'
        model.write_bytes(b'unloadable test fixture')
        (d/'experiment_info.json').write_text(json.dumps(dict(task='regression',model_sha256=sha(model))))
        (d/'scalers.json').write_text('{"fit_split":"train"}')
        (d/'train_config.json').write_text('{"task":"regression","class_threshold":1.5,"seed":42,"model":{"ablation_mode":"Full+Phys","layer_index":2}}')
        data = d/'data_splits'
        data.mkdir()
        manifest = {}
        for key,seq in [('train','AAA'),('val','CCC'),('test','DDD')]:
            f = data/(key+'.csv')
            f.write_text('sequence,ap,label\n'+seq+',1.5,0\n')
            manifest[key]=dict(n_samples=1,sha256=sha(f))
        (data/'data_manifest.json').write_text(json.dumps(dict(splits=manifest)))
        (d/'test_predictions.csv').write_text('sequence,ap,label,predicted_ap\nDDD,1.5,0,1.75\n')
        values = dict(n=1,mae=.25,mse=.0625,rmse=.25,r2=None,pearson_r=None,spearman_r=None,units='original AP scale')
        (d/'final_metrics.json').write_text(json.dumps(dict(task='regression',test=dict(regression=values))))

    def test_manifest_and_mismatch(self):
        check(self.d,'regression')
        (self.d/'best_model/model.pt').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            check(self.d,'regression')

    def test_recalculation(self):
        verify(self.d)
        (self.d/'test_predictions.csv').write_text('sequence,ap,label,predicted_ap\nDDD,1.5,0,1.80\n')
        with self.assertRaises(ValueError):
            verify(self.d)

    def test_boundary(self):
        (self.d/'test_predictions.csv').write_text('sequence,ap,label,predicted_ap\nDDD,1.5,1,1.75\n')
        with self.assertRaises(ValueError):
            check(self.d,'regression')

    def test_classifier_recalculation(self):
        from safp.metrics import classification_metrics
        values = classification_metrics([0,1],[.5,.8])
        (self.d/'final_metrics.json').write_text(json.dumps(dict(task='classification',test=dict(classification=values)),default=float))
        (self.d/'test_predictions.csv').write_text('sequence,ap,label,prob_safp,predicted_label,predicted_class\nAAA,1.5,0,0.5,0,Non-SAFP\nCCC,1.8,1,0.8,1,SAFP\n')
        verify(self.d)
