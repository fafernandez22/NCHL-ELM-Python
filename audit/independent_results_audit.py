"""Independent reconstruction of all outer fits and inner model choices.

Reads the saved CSVs and public Wine dataset, without calling the production
estimator or experiment functions. Uses spectral decomposition of Eq.(2).
"""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

# Explicit operator expansion of Eq.(2), independently derived in the core audit.
from independent_core_audit import quadratic

ROOT = Path(__file__).resolve().parents[1]
MODES = ('classification', 'regression')
FULL = list(product((10,20,30,40,50), (1e-7,1e-2,1e-1,1.,1e5), (1e-7,1e-2,1e3)))
COMPACT = list(product((10,20), (1e-2,1e-1), (1e-7,1e-2)))


def load_csv(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def data():
    dataset=load_wine()
    stored=np.loadtxt(ROOT/'data'/'wine.csv',delimiter=',',skiprows=1)
    assert stored.shape == (178,15)
    assert_array_equal(stored[:,0],np.arange(178))
    assert_allclose(stored[:,1:-1],dataset.data,rtol=0,atol=0)
    assert_array_equal(stored[:,-1],dataset.target)
    return dataset.data,dataset.target


def fit_predict(X, target, tr, te, mode, params, seed, explicit=False):
    D,gamma,delta=params
    # The complete transformation is fitted to the specified training indices.
    Xtr = X[tr]
    mean=Xtr.mean(axis=0); scale=Xtr.std(axis=0)
    scale[scale==0]=1
    weight=np.random.default_rng(seed).random((D,X.shape[1])).T
    hidden=expit(((Xtr-mean)/scale)@weight)
    y_tr=target[tr]
    if mode=='regression':
        ymin=y_tr.min(); span=y_tr.max()-ymin
        span=span if span>0 else 1.
        t=(y_tr-ymin)/span
    else:
        t=np.array(y_tr[:,None]==np.unique(y_tr)[None,:],dtype=float)
        ymin=span=None
    # Expand original objective, obtaining the quadratic coefficient R, whose
    # Hessian is 2R and which is gamma/D times the published system matrix A.
    if explicit:
        R,h=quadratic(hidden,t,gamma,delta)
    else:
        # Equivalent expansion: diversity = sum_d ||b_d||² - D||f||².
        # Stable diagonal uses (C - lambda*(D-1))/D = gamma exactly.
        G=np.einsum('ni,nj->ij',hidden,hidden,optimize=True)
        lam=gamma*delta; C=D*gamma+(D-1)*lam
        R=(C+lam)/D**2*G
        R[np.diag_indices(D)]=(1+gamma*np.diag(G))/D
        h=C/D*(hidden.T@t)
    values,basis=np.linalg.eigh(R)
    eig_A=values*D/gamma
    tol=100*np.finfo(float).eps*D*max(1.,np.max(np.abs(eig_A)))
    if eig_A[0]<=tol:
        return None
    coords=basis.T@h
    beta=basis@(coords/(values[:,None] if coords.ndim==2 else values))
    scores=expit(((X[te]-mean)/scale)@weight)@beta/D
    out={'min_eigenvalue':eig_A[0],'max_eigenvalue':eig_A[-1],
         'condition_number':eig_A[-1]/eig_A[0],'pd_tolerance':tol}
    if mode=='regression':
        scaled_actual=(target[te]-ymin)/span
        error=scores-scaled_actual
        loss=np.sqrt(np.mean(error**2))
        out.update({'prediction':scores*span+ymin,'scaled_prediction':scores,
                    'scaled_actual':scaled_actual,'rmse_scaled':loss,
                    'rmse_original':np.sqrt(np.mean((scores*span+ymin-target[te])**2)),
                    'printed_eq4_scaled':np.linalg.norm(error)/len(te),
                    'target_min':ymin,'target_span':span,'loss':loss})
    else:
        pred=np.unique(y_tr)[np.argmax(scores,axis=1)]
        out.update({'prediction':pred,'scores':scores,'accuracy':np.mean(pred==target[te]),
                    'loss':np.mean(pred!=target[te])})
    return out


def check_selection(X,target,labels,tr,te,mode,fold,repeat,grid,observed):
    ranked=[]; rejected=0
    inner=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=2022+fold).split(tr,labels[tr]))
    for i,params in enumerate(grid):
        losses=[]
        for j,(a,b) in enumerate(inner):
            # Both relative indices point only to outer training rows.
            assert len(np.intersect1d(tr[a],te))==0
            assert len(np.intersect1d(tr[b],te))==0
            fit=fit_predict(X,target,tr[a],tr[b],mode,params,100000+1000*fold+100*repeat+j)
            if fit is None:
                rejected+=1; break
            losses.append(fit['loss'])
        if len(losses)==5:
            ranked.append((np.mean(losses),i,params))
    ranked.sort()
    outer_rejected=0
    for loss,_,params in ranked:
        fit=fit_predict(X,target,tr,tr[:1],mode,params,100099+1000*fold+100*repeat)
        if fit is None:
            outer_rejected+=1; continue
        break
    else:
        raise AssertionError('No valid outer fit')
    assert params == (int(observed['D']),float(observed['gamma']),float(observed['delta'])), (mode,fold,repeat,params,observed)
    assert_allclose(loss,float(observed['inner_loss']),rtol=1e-8,atol=1e-10)
    assert rejected==int(observed['inner_rejections'])
    assert outer_rejected==int(observed['outer_rejections'])


def audit(output, full_nested=True):
    X_all,labels=data()
    folds=load_csv(output/'folds.csv'); predictions=load_csv(output/'predictions.csv')
    summary=json.loads((output/'summary.json').read_text())
    assert len(folds)==60 and len(predictions)==1068
    assert summary['outer_folds']==10 and summary['inner_folds']==5 and summary['repeats_per_fold']==3
    assert summary['split_seed']==2021 and summary['prediction_rows']==1068
    grid=FULL if summary['grid']=='full' else COMPACT
    assert summary['grid_size']==len(grid)
    foldmap={(r['mode'],int(r['fold']),int(r['repeat'])):r for r in folds}
    assert len(foldmap)==60
    predmap={k:[] for k in foldmap}
    for p in predictions:
        predmap[(p['mode'],int(p['fold']),int(p['repeat']))].append(p)
    splits=list(StratifiedKFold(n_splits=10,shuffle=True,random_state=2021).split(X_all,labels))
    for mode in MODES:
        X,target=(X_all,labels) if mode=='classification' else (X_all[:,1:],X_all[:,0])
        assert X.shape[1]==(13 if mode=='classification' else 12)
        metrics=('accuracy',) if mode=='classification' else ('rmse_scaled','rmse_original','printed_eq4_scaled')
        metric_values={m:[] for m in metrics}
        coverage={r:[] for r in range(3)}
        checked_nested=0
        for fold,(tr,te) in enumerate(splits):
            for repeat in range(3):
                k=(mode,fold,repeat); observed=foldmap[k]; rows=predmap[k]
                seed=100099+1000*fold+100*repeat
                params=(int(observed['D']),float(observed['gamma']),float(observed['delta']))
                assert params in grid and int(observed['seed'])==seed
                assert int(observed['n_train'])==len(tr) and int(observed['n_test'])==len(te)
                assert len(rows)==len(te)
                assert_array_equal([int(p['row_id']) for p in rows],te)
                coverage[repeat].extend(te.tolist())
                fit=fit_predict(X,target,tr,te,mode,params,seed,explicit=True)
                assert fit is not None, k
                assert_array_equal([float(p['actual']) for p in rows],target[te])
                assert_allclose([float(p['prediction']) for p in rows],fit['prediction'],rtol=1e-7,atol=1e-9)
                if mode=='regression':
                    for field in ('scaled_prediction','scaled_actual'):
                        assert_allclose([float(p[field]) for p in rows],fit[field],rtol=1e-7,atol=1e-9)
                    for field in ('target_min','target_span'):
                        assert_allclose(float(observed[field]),fit[field])
                else:
                    assert_allclose([[float(p[f'score_{j}']) for j in range(3)] for p in rows],fit['scores'],rtol=1e-7,atol=1e-9)
                for field in (*metrics,'min_eigenvalue','max_eigenvalue','condition_number','pd_tolerance'):
                    assert_allclose(float(observed[field]),fit[field],rtol=1e-7,atol=1e-9)
                assert 0<=float(observed['relative_residual'])<1e-10
                for m in metrics: metric_values[m].append(fit[m])
                if full_nested or (fold,repeat) in {(0,0),(7,2)}:
                    check_selection(X,target,labels,tr,te,mode,fold,repeat,grid,observed)
                    checked_nested+=1
        for rows in coverage.values(): assert sorted(rows)==list(range(178))
        result=summary['results'][mode]; assert result['outer_fits']==30
        for m,values in metric_values.items():
            assert_allclose([result[m]['mean'],result[m]['std']],[np.mean(values),np.std(values,ddof=1)],rtol=1e-7,atol=1e-9)
        observed_folds=[r for r in folds if r['mode']==mode]
        for field in ('inner_rejections','outer_rejections'):
            assert result[field]==sum(int(r[field]) for r in observed_folds)
        assert_allclose(result['min_eigenvalue'],min(float(r['min_eigenvalue']) for r in observed_folds))
        assert_allclose(result['max_relative_residual'],max(float(r['relative_residual']) for r in observed_folds),rtol=0,atol=0)
        print(f'PASS: {mode}: 30 fits, 534 held-out predictions, spectra, all metrics, test coverage, summary, independently reselected {checked_nested} nested grids')
    print('PASS: CSV is exactly UCI Wine from sklearn; same stratified input rows; no hidden alcohol regression predictor; train-only feature/target transforms; outer test not used for nested selection')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--sample-nested',action='store_true',help='check only two nested grids per mode (all outer fits are always verified)')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        audit(args.output,not args.sample_nested)
