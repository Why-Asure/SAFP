"""Reload both independent single-task models and compare predictions on their saved test set."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from safp.runner import predict_dataframe
from tools.audit import check

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('classification',type=Path)
    p.add_argument('regression',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--limit',type=int,default=0,help='0 = full test set')
    a = p.parse_args()
    if a.limit < 0 or a.batch_size <= 0:
        p.error('Invalid limit or batch size')
    if check(a.classification,'classification') != check(a.regression,'regression'):
        p.error('Different data split hashes')
    for run,col in [(a.classification,'prob_safp'),(a.regression,'predicted_ap')]:
        df=pd.read_csv(run/'test_predictions.csv',keep_default_na=False,nrows=a.limit or None)
        pred,_=predict_dataframe(run,df[['sequence']].copy(),device=a.device,batch_size=a.batch_size)
        if df.sequence.tolist()!=pred.sequence.tolist():
            raise ValueError('Sequence order changed')
        np.testing.assert_allclose(pred[col],df[col],rtol=2e-5,atol=2e-6,equal_nan=False)
        if col=='prob_safp':
            np.testing.assert_array_equal(pred.predicted_label,df.predicted_label)
        print(col,'n=',len(df),'max absolute difference=',float((pred[col]-df[col]).abs().max()))
if __name__=='__main__':
    main()
