"""Independent recomputation of headline numbers, sharing no code with boss_econ.py."""
from bossbid import io
import numpy as np, pandas as pd
d = io.load_dev()
d = d[d.regular_term]
key = ['term','course','section']
r = d[(d.window=='Round 1 Window 1') & d.in_model & (d.session=='Regular Academic Session')]
filled = r[(r.after_vacancy<=0) & r.had_bids][key+['min_bid','median_bid']].rename(columns={'min_bid':'m0','median_bid':'M0'})
print('R1W1 filled sections', len(filled))
late = d[d.in_model & d.window.str.startswith('Round 2A')].merge(filled, on=key)
late = late[late.seats.between(1,2)]
for w,s in late.groupby('window'):
    nb = (~s.had_bids).mean(); f10 = ((s.after_vacancy<=0)&s.had_bids&(s.min_bid<=10.5)).mean()
    print(w, len(s), 'no bidder %.3f filled<=10.50 %.3f'%(nb,f10))
a1 = d[d.in_model & (d.window=='Round 1A Window 1')].merge(filled, on=key)
a1 = a1[(a1.seats<=2)&(a1.after_vacancy<=0)&a1.had_bids]
print('1AW1 1-2 seats filled: median ratio to R1W1 min %.3f, share at or above R1W1 min %.3f, n %d'%((a1.min_bid/a1.m0).median(), (a1.min_bid>=a1.m0).mean(), len(a1)))
# Two-winner exact tie
x = d[d.in_model & d.had_bids & (d.min_bid>10.5) & (d.session=='Regular Academic Session') & ~d.window.str.contains('Incoming')].copy()
x['k'] = x.seats-x.after_vacancy
x = x[x.enrolled==x.opening_vacancy-x.after_vacancy]
print('tie k=2 %.3f  k=3 %.3f'%((x[x.k==2].min_bid==x[x.k==2].median_bid).mean(), (x[x.k==3].min_bid==x[x.k==3].median_bid).mean()))
# Seats visible at 1AW1 for filled sections: reserve split
op = r[key+['capacity','opening_vacancy']].assign(res=lambda f:f.capacity-f.opening_vacancy)
q = d[d.window=='Round 1A Window 1'].merge(filled,on=key).merge(op[key+['res']],on=key)
print(q.groupby(pd.cut(q.res,[-100,0,4,9,1000])).seats.apply(lambda s:(s>0).mean()).round(3).to_dict())
# Term-pair T2-T1 same AY
p = r[r.had_bids & r.instructor.notna()].assign(pair=lambda f:f.course+'|'+f.instructor, ly=lambda f:np.log(f.median_bid)).groupby(['start_year','term_code','pair']).ly.mean().unstack('term_code')
dd=(p['2']-p['1']).dropna(); print('T2-T1 same AY dlog %.4f se %.4f n %d'%(dd.mean(), dd.std()/len(dd)**.5, len(dd)))
