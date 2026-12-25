"""小型人工样例。比较 C++ 核查与独立逐字符实现，检查划分和合表保护。"""
import itertools
import random
import shutil
import tempfile
from pathlib import Path
import sys
import unittest
import zipfile
import pandas as pd
from tools.import_archives import checked_path, allowed
from tools.pair_lco import combine
from tools.graph_audit import compile_checker,run
from safp.data import locate_existing_splits


def reference(a,b,mode):
    if len(a)<len(b):
        a,b=b,a
    shifts=range(len(a)-len(b)+1) if mode=='contained' else range(1-len(b),len(a))
    return max(sum(a[j+s]==x for j,x in enumerate(b) if 0<=j+s<len(a)) for s in shifts)/len(a)


class ArchiveTest(unittest.TestCase):
    def test_zip(self):
        with self.assertRaises(ValueError):
            checked_path(zipfile.ZipInfo('name/../../x.csv'),'name')
        self.assertFalse(allowed('esm2',Path('SAP_Recognition/output/test_predictions.csv')))
        self.assertFalse(allowed('ab',Path('结果.zip')))
        self.assertTrue(allowed('ab',Path('结果/02_exhaustive/exhaustive_summary.csv')))

    def test_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            for split in ['train','valid','test']:
                (Path(folder)/(split+'_split.csv')).touch()
            self.assertEqual(locate_existing_splits(folder)['val'].name,'valid_split.csv')

    def test_match(self):
        c=pd.DataFrame(dict(sequence=['AAA','YYY'],ap=[1.5,1.8],label=[0,1],prob_safp=[.5,.9],predicted_label=[0,1]))
        r=c[['sequence','ap','label']].copy().iloc[::-1]
        r['predicted_ap']=[1.84,1.51]
        g=pd.DataFrame(dict(sequence=['YYY','AAA'],class_label=[1,0],reg_label_raw=[1.8,1.5],max_similarity_to_train=[.625,.5]))
        self.assertEqual(combine(c,r,g).pred_reg_label.tolist(),[1.51,1.84])
        with self.assertRaises(ValueError):
            combine(c,r.iloc[:1],g)
        with self.assertRaises(ValueError):
            combine(c,r,g.assign(max_similarity_to_train=[.65,.5]))
        with self.assertRaises(ValueError):
            combine(c,r.assign(ap=[1.81,1.5]),g)

    @unittest.skipUnless(shutil.which('g++') and sys.platform.startswith('linux'),'需要 Linux g++ 和 OpenMP')
    def test_graph_modes(self):
        rng=random.Random(68)
        items=['ACDEF','CDEFG','ACDEFG','DEFGH','WWWWW','AAAAAAAAAA','WYYDD','F','FY']
        for n in range(1,11):
            for _ in range(10):
                s=''.join(rng.choices('ACDEF',k=n))
                if s not in items:
                    items.append(s)
        with tempfile.TemporaryDirectory() as d:
            binary=Path(d)/'test'
            csv=Path(d)/'out.csv'
            compile_checker(binary)
            data=run(binary,'\n'.join(items),csv,2)
            for mode in ['contained','overhang']:
                pairs=set(itertools.combinations(range(len(items)),2))
                want={(i,j) for i,j in pairs if reference(items[i],items[j],mode)>=.65}
                self.assertEqual(want,set(data[data[mode]==1][['i','j']].itertuples(index=False,name=None)))
                payload='\n'.join(s+(' train' if i%2 else ' test') for i,s in enumerate(items))
                scores=run(binary,payload,csv,2,mode)
                for i,v in scores.itertuples(index=False,name=None):
                    self.assertAlmostEqual(v,max(reference(items[i],s,mode) for s in items[1::2]))


if __name__=='__main__':
    unittest.main()
