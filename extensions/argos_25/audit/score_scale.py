from primary25 import *
def main():
    reports=[]
    for k in ('M2','M3'):
        rows=rec(A/(k+'_decision.csv'))
        branch={(r['key'],int(r['action'])):r for r in rec(A/(k+'_branches.csv')) if r['probe']=='1'}
        for m,prefix in [('F','full'),('mask','mask')]:
            n=len(rows)
            y=np.array([[int(branch[r['key'],a]['ok']) for a in range(4)] for r in rows])
            pred=np.array([[float(r[prefix+'_'+str(a)]) for a in range(4)] for r in rows])
            valid=np.array([bool(int(r['eligible'])) for r in rows])
            selected=pred.argmax(1);clipped=np.clip(pred,0.,1.);s2=clipped.argmax(1)
            ix=np.arange(n)
            valid_p=clipped[valid];valid_y=y[valid];p=clipped[ix,selected][valid];out=y[ix,selected][valid]
            gap=np.sort(pred,axis=1)[:,-1]-np.sort(pred,axis=1)[:,-2]
            reports.append(dict(split=k,mode=m,n=n,n_valid=valid.sum(),scores_gt1=(pred[valid]>1).sum(),scores_lt0=(pred[valid]<0).sum(),
                all_score_avg=valid_p.mean(),all_success=valid_y.mean(),brier=((valid_p-valid_y)**2).mean(),selected_avg=p.mean(),selected_success=out.mean(),
                chosen_brier=((p-out)**2).mean(),gap_median=np.median(gap[valid]),clip_choice_changes=((selected!=s2)&valid).sum(),clip_ok=y[ix,s2].sum(),raw_ok=y[ix,selected].sum(),
                possible=y.max(1).sum(),all_or_none=(valid&(y.sum(1)%4==0)).sum()))
        print(k,[r['key'] for r in rows if r['F_ok']!=r['mask_ok']])
    write(A/'score_scale.csv',reports)
if __name__=='__main__':main()
