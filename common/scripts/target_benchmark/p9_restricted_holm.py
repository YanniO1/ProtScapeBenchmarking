"""Additional exploratory Holm families for indication-restricted fold 0."""
import argparse
from pathlib import Path
import pandas as pd
from p8_statistics import holm
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
for mode in ['global','degree_stratified']:
    d=pd.read_csv(a.out/f'{mode}_summary.csv')
    s=d.query('scope=="fold0_clean" and metric=="ap" and arm in ["A","C"]').copy()
    assert len(s)==8
    s['p_holm_restricted_AP_8_exploratory']=holm(s.p_upper)
    s.to_csv(a.out/f'{mode}_restricted_holm_exploratory.csv',index=False)
