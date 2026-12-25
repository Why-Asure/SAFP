"""用微型随机骨干检查历史模型的完整 state_dict 与两个适配器接口，不使用真正的实验权重。"""
from pathlib import Path
import json
import os
import runpy
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import EsmForSequenceClassification, EsmTokenizer
from peft import get_peft_model, LoraConfig, TaskType

ROOT=Path(__file__).resolve().parents[1]


class LegacyAdapterTest(unittest.TestCase):
    def test_legacy_joint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            source=ROOT/'workflows/legacy_train/esm_multiframework_save_splits.py'
            make_tiny=runpy.run_path(str(ROOT/'tests/test_integration.py'))['make_tiny_esm']
            base=make_tiny(out/'random')
            dst=out/'best_model'
            tok=EsmTokenizer.from_pretrained(base)
            tok.save_pretrained(dst)
            mod=runpy.run_path(str(source))
            bb=EsmForSequenceClassification.from_pretrained(base,num_labels=2)
            cfg=LoraConfig(task_type=TaskType.SEQ_CLS,r=mod['LORA_R'],lora_alpha=mod['LORA_ALPHA'],
                           lora_dropout=mod['LORA_DROPOUT'],target_modules=mod['LORA_TARGET_MODULES'],
                           modules_to_save=['classifier'])
            model=mod['MultiTaskAdvancedESM'](get_peft_model(bb,cfg),'Full+Phys','Uncertainty',32)
            model.eval()
            params={k:v.contiguous().clone() for k,v in model.state_dict().items()}
            save_file(params,dst/'model.safetensors')
            (out/'scaler_info.json').write_text(json.dumps(dict(reg_scaler_mean=0.,reg_scaler_scale=1.,
                            phys_scaler_mean=[0.]*5,phys_scaler_scale=[1.]*5)))
            seqs=['ACDEG','MSTPA']
            features=torch.tensor([mod['extract_physchem_features'](x) for x in seqs],dtype=torch.float32)
            enc=tok(seqs,padding='max_length',max_length=mod['MAX_LEN'],return_tensors='pt')
            with torch.no_grad():
                cls,reg=model(input_ids=enc.input_ids,attention_mask=enc.attention_mask,phys_features=features).logits
            with patch.dict(os.environ,{'SAFP_LEGACY_BASE':str(base)}):
                for folder in ['search','ab']:
                    pred=runpy.run_path(str(ROOT/'workflows'/folder/'model_adapter.py'))['SingleRunPredictor']
                    got=pred(source,out,device='cpu').predict(seqs)
                    np.testing.assert_allclose(got['AP'],reg.numpy().reshape(-1),atol=1e-6)
                    np.testing.assert_allclose(got['P_SA'],torch.softmax(cls,dim=1)[:,1].numpy(),atol=1e-6)
                params.pop(next(iter(params)))
                save_file(params,dst/'model.safetensors')
                with self.assertRaises(RuntimeError):
                    pred(source,out,device='cpu')
