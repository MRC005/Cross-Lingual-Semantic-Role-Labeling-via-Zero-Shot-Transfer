"""Re-score the seed-42 models (kaggle/k7 predictions) on the gold-check sample, against the
projected (silver) UP 2.0 labels and the authors' corrected labels, with sentence-level bootstrap CIs.
Writes experiments/results/gold_check_rescore.json. Run from the repository root."""
import json, openpyxl, warnings, random, collections; warnings.filterwarnings('ignore')
P=json.load(open('experiments/results/kaggle/srl-k7-predictions/results/predictions.json',encoding='utf-8'))
def cnt(g,p):
    g=['O' if x=='B-V' else x for x in g]; p=['O' if x=='B-V' else x for x in p]
    tp=sum(a==b!='O' for a,b in zip(g,p)); return tp, sum(b!='O' for b in p)-tp, sum(a!='O' for a in g)-tp
def f1(cs,idx):
    tp=sum(cs[i][0] for i in idx); fp=sum(cs[i][1] for i in idx); fn=sum(cs[i][2] for i in idx)
    return 2*tp/(2*tp+fp+fn) if tp else 0
res={}
for l in ['hi','ta']:
    ws=openpyxl.load_workbook(f'paper_revision/annotation/gold_check_{l}.xlsx')['check']
    inst=collections.OrderedDict()
    for r in ws.iter_rows(min_row=2,values_only=True):
        if r[0] is None: continue
        inst.setdefault(r[0],[]).append(r)
    key={(s,p):i for i,(s,p) in enumerate(zip(P['sid'][l],P['pred_idx'][l]))}
    silver=[];corr=[];idx=[];sids=[]
    for k,v in inst.items():
        sid=v[0][1]; pi=[r[2]-1 for r in v if r[4]=='yes'][0]
        i=key[(sid,pi)]
        g=P['gold'][l][i]
        s=['B-V' if r[4]=='yes' else ('O' if (r[5] or 'O')=='O' else 'B-'+r[5]) for r in v]
        c=['B-V' if r[4]=='yes' else ('O' if (r[6] or 'O')=='O' else 'B-'+r[6]) for r in v]
        assert s==g,(l,k)
        silver.append(s);corr.append(c);idx.append(i);sids.append(sid)
    print(f'== {l}: {len(idx)} instances, {len(set(sids))} sentences; silver-vs-corrected F1 {f1([cnt(c,s) for c,s in zip(corr,silver)],range(len(idx))):.3f}')
    models=['zs_single','pm','k100','joint','joint_en']+(['ta_all'] if l=='ta' else [])
    cl=collections.defaultdict(list)
    for j,s in enumerate(sids): cl[s].append(j)
    keys=list(cl); rng=random.Random(13)
    boots=[[j for kk in (rng.choice(keys) for _ in keys) for j in cl[kk]] for _ in range(2000)]
    for m in models:
        pr=[(P[m] if m=='ta_all' else P[m][l])[i] for i in idx]
        cs=[cnt(s,p) for s,p in zip(silver,pr)]; cc=[cnt(c,p) for c,p in zip(corr,pr)]
        a=range(len(idx)); fs,fc=f1(cs,a),f1(cc,a)
        d=sorted(f1(cc,b)-f1(cs,b) for b in boots)
        lo=lambda cs_: sorted(f1(cs_,b) for b in boots)
        cis=lo(cs); cic=lo(cc)
        print(f'{m:10s} silver {fs:.3f} [{cis[50]:.3f},{cis[1949]:.3f}]  corrected {fc:.3f} [{cic[50]:.3f},{cic[1949]:.3f}]  diff {fc-fs:+.3f} [{d[50]:+.3f},{d[1949]:+.3f}]')
        res[f'{l}:{m}']=dict(silver=fs,corrected=fc,diff=fc-fs,diff_ci=[d[50],d[1949]],silver_ci=[cis[50],cis[1949]],corr_ci=[cic[50],cic[1949]])
json.dump(res,open('experiments/results/gold_check_rescore.json','w'),indent=1)

print('--- paired differences on corrected labels')
for l in ['hi','ta']:
    ws=openpyxl.load_workbook(f'paper_revision/annotation/gold_check_{l}.xlsx')['check']
    inst=collections.OrderedDict()
    for r in ws.iter_rows(min_row=2,values_only=True):
        if r[0] is None: continue
        inst.setdefault(r[0],[]).append(r)
    key={(s,p):i for i,(s,p) in enumerate(zip(P['sid'][l],P['pred_idx'][l]))}
    corr=[];idx=[];sids=[]
    for k,v in inst.items():
        sid=v[0][1]; pi=[r[2]-1 for r in v if r[4]=='yes'][0]
        idx.append(key[(sid,pi)]); sids.append(sid)
        corr.append(['B-V' if r[4]=='yes' else ('O' if (r[6] or 'O')=='O' else 'B-'+r[6]) for r in v])
    cl=collections.defaultdict(list)
    for j,s in enumerate(sids): cl[s].append(j)
    keys=list(cl); rng=random.Random(13)
    boots=[[j for kk in (rng.choice(keys) for _ in keys) for j in cl[kk]] for _ in range(2000)]
    for a,b in [('k100','pm'),('joint','pm'),('joint','k100'),('joint_en','joint')]:
        ca=[cnt(c,P[a][l][i]) for c,i in zip(corr,idx)]; cb=[cnt(c,P[b][l][i]) for c,i in zip(corr,idx)]
        d=sorted(f1(ca,x)-f1(cb,x) for x in boots); full=f1(ca,range(len(idx)))-f1(cb,range(len(idx)))
        p=2*min(sum(x<=0 for x in d),sum(x>=0 for x in d))/2000
        print(f'{l} {a}-{b}: {full:+.3f} [{d[50]:+.3f},{d[1949]:+.3f}] p={min(p,1):.3f}')
        res[f'{l}:{a}-{b}:corrected']=dict(diff=full,ci=[d[50],d[1949]],p=min(p,1))
json.dump(res,open('experiments/results/gold_check_rescore.json','w'),indent=1)
