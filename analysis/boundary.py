"""Exercise the zero boundary with the public scorer and all saved penalties."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cord'))
import estimator

def check():
    # A two-relation typed path on five nodes, all nodes of distinct types.
    k = (0,1,2,3,4, 1,0,0,0, 1,0,0, 2,0, 2)
    for n in (1,2,4,8,16,144,24576):
        h = {k:n}
        result = estimator.estimate(h,h)
        assert result['J']==0 and result['B']['weight']==1
        assert result['obs']['new']==0 and result['matched']['new']==0
    assert estimator.combine(0,0,-0.2)['new']==0
    assert estimator.combine(.2,.2,.1)['new']==0
    assert estimator.combine(.2,.1,.05)['weight']==.5

    frame = pd.read_csv(sys.argv[1],float_precision="round_trip")
    for y, size in [('B',20946),('C',20946),('M',20934)]:
        df = frame.dropna(subset=[y+'_new'])
        assert len(df)==size
        cap=1-df.B_new if y=='C' else np.ones(size)
        a,b,c=(df[y+'_'+col].to_numpy() for col in ('raw','noise','base'))
        got = np.array([estimator.combine(*v)['new'] for v in zip(a,b,c,cap)])
        delta = np.max(abs(df[y+'_new'].to_numpy()-got))
        assert delta<2e-16, (y,delta)
        print('Eq. (11)',y,size,'maximum difference',delta)

if __name__=="__main__":
    check()
