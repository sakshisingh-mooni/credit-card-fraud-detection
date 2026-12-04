"""
threshold_oof.py: choose the decision threshold WITHOUT looking at the test set.

Why: the notebook (section 7.4) picked threshold 0.99 by sweeping F1 on y_test, so the
test metrics at that threshold are optimistic. Here the threshold is chosen on
out-of-fold (OOF) predictions from 5-fold stratified CV on the TRAINING set only,
and the test set is scored once at the end.

Usage: python threshold_oof.py            (prints results, writes results/threshold_oof.json)
       python threshold_oof.py --write    (also updates model/metadata.json optimal_threshold)
Same split, features and XGBoost settings as credit_card_fraud_detection_v2.ipynb.
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
import xgboost as xgb

RANDOM_STATE = 42
df = pd.read_csv('creditcard.csv')
feature_cols = [f'V{i}' for i in range(1, 29)] + ['Time', 'Amount']
X, y = df[feature_cols], df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
spw = (y_train == 0).sum() / (y_train == 1).sum()

def make_pipe():
    pre = ColumnTransformer([('scale_time_amount', StandardScaler(), [28, 29])],
                            remainder='passthrough', verbose_feature_names_out=False)
    clf = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, scale_pos_weight=spw,
                            subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                            random_state=RANDOM_STATE, verbosity=0, eval_metric='aucpr')
    return Pipeline([('preprocessor', pre), ('classifier', clf)])

# 1) out-of-fold probabilities on the training set
oof = np.zeros(len(y_train))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
fold_pr = []
for tr, va in cv.split(X_train, y_train):
    p = make_pipe().fit(X_train.iloc[tr], y_train.iloc[tr])
    oof[va] = p.predict_proba(X_train.iloc[va])[:, 1]
    fold_pr.append(average_precision_score(y_train.iloc[va], oof[va]))

grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
oof_f1 = [f1_score(y_train, (oof >= t).astype(int), zero_division=0) for t in grid]
t_oof = float(grid[int(np.argmax(oof_f1))])

# 2) final model on all training rows, test scored once
final = make_pipe().fit(X_train, y_train)
pt = final.predict_proba(X_test)[:, 1]

def at(t):
    pred = (pt >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {'threshold': t, 'precision': round(precision_score(y_test, pred, zero_division=0), 4),
            'recall': round(recall_score(y_test, pred, zero_division=0), 4),
            'f1': round(f1_score(y_test, pred, zero_division=0), 4),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)}

test_f1 = [f1_score(y_test, (pt >= t).astype(int), zero_division=0) for t in grid]
res = {
    'fraud_rate_train': round(float(y_train.mean()), 6), 'scale_pos_weight': round(float(spw), 1),
    'cv_pr_auc_mean': round(float(np.mean(fold_pr)), 4), 'cv_pr_auc_std': round(float(np.std(fold_pr)), 4),
    'oof_pr_auc': round(float(average_precision_score(y_train, oof)), 4),
    'test_pr_auc': round(float(average_precision_score(y_test, pt)), 4),
    'test_roc_auc': round(float(roc_auc_score(y_test, pt)), 4),
    'threshold_chosen_on_oof': t_oof, 'oof_f1_at_threshold': round(float(max(oof_f1)), 4),
    'test_at_oof_threshold': at(t_oof),
    'test_at_0.5': at(0.5),
    'old_test_tuned_threshold_for_reference': float(grid[int(np.argmax(test_f1))]),
    'test_at_old_0.99': at(0.99),
    'versions': {'sklearn': __import__('sklearn').__version__, 'xgboost': xgb.__version__},
}
print(json.dumps(res, indent=2))
os.makedirs('results', exist_ok=True)
json.dump(res, open('results/threshold_oof.json', 'w'), indent=2)
if '--write' in sys.argv:
    m = json.load(open('model/metadata.json'))
    m['optimal_threshold'] = t_oof
    m['threshold_selection'] = 'max F1 on 5-fold out-of-fold predictions (training set only); see threshold_oof.py'
    json.dump(m, open('model/metadata.json', 'w'), indent=2)
    print('metadata.json optimal_threshold ->', t_oof)
