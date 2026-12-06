"""AIP-03 data pipeline: load, filter, clean, analyze, visualize, export.

The school == 'GP' subset is a PROPOSED unique filter. Obtain instructor
approval before treating it as the final approved subset.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILE = PROJECT_ROOT / 'data' / 'student-por.csv'
OUTPUT_DIR = PROJECT_ROOT / 'outputs'
STATIC_DIR = OUTPUT_DIR / 'static'
ANIMATION_DIR = OUTPUT_DIR / 'animations'
TABLE_DIR = OUTPUT_DIR / 'tables'

# Proposed distinct subset: Portuguese school GP. Instructor approval pending.
UNIQUE_FILTER = {'column': 'school', 'operator': '==', 'value': 'GP',
                 'status': 'PROPOSED — instructor approval required'}
TARGET_COLUMN = 'G3'
PASS_THRESHOLD = 10
NUMERIC_VARIABLES = ['age', 'studytime', 'absences', 'G3']
GROUP_COLUMN = 'sex'
RANDOM_STATE = 42


def load_dataset(path: Path = SOURCE_FILE) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f'Original dataset not found: {path.name}')
    frame = pd.read_csv(path, sep=';')
    if frame.empty:
        raise ValueError('The original dataset contains no records.')
    required = {'school', 'sex', 'age', 'studytime', 'absences', 'G1', 'G2', 'G3'}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f'Dataset is missing required columns: {", ".join(missing)}')
    return frame, {'source_file': path.name, 'source_rows': int(len(frame)),
                   'source_columns': int(len(frame.columns)),
                   'missing_values_before': int(frame.isna().sum().sum()),
                   'duplicate_rows_before': int(frame.duplicated().sum())}


def apply_unique_filter(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply proposed school filter; change only after instructor approval."""
    if UNIQUE_FILTER['column'] not in frame:
        raise ValueError('Configured unique-filter column is unavailable.')
    filtered = frame.loc[frame[UNIQUE_FILTER['column']] == UNIQUE_FILTER['value']].copy()
    if filtered.empty:
        raise ValueError('The proposed unique filter produced an empty subset.')
    info = {**UNIQUE_FILTER, 'rows_before': int(len(frame)), 'rows_after': int(len(filtered)),
            'rows_excluded': int(len(frame) - len(filtered))}
    return filtered, info


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    data = frame.copy()
    before = len(data)
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    numeric_cols = ['age', 'studytime', 'absences', 'G1', 'G2', 'G3']
    conversion_failures = {}
    for col in numeric_cols:
        original_non_null = data[col].notna()
        converted = pd.to_numeric(data[col], errors='coerce')
        conversion_failures[col] = int((original_non_null & converted.isna()).sum())
        data[col] = converted
    missing_before_fill = int(data[numeric_cols].isna().sum().sum())
    # Preserve source and do not invent replacements: rows missing target/group/required
    # numeric fields are excluded; predictor missingness is imputed inside the model.
    required = ['G3', 'sex', 'age', 'studytime', 'absences']
    invalid_grade = int((~data['G3'].between(0, 20)).fillna(True).sum())
    data = data.loc[data['G3'].between(0, 20) & data['sex'].notna()
                    & data[['age', 'studytime', 'absences']].notna().all(axis=1)].copy()
    if data.empty:
        raise ValueError('No valid rows remain after cleaning.')
    data['passed'] = (data['G3'] >= PASS_THRESHOLD).astype(int)
    summary = {'rows_before_cleaning': int(before), 'exact_duplicates_removed': duplicate_count,
               'numeric_conversion_failures': conversion_failures,
               'missing_numeric_cells_before_exclusion': missing_before_fill,
               'invalid_grade_rows_flagged': invalid_grade,
               'rows_after_cleaning': int(len(data)),
               'rows_excluded_during_cleaning': int(before - len(data)),
               'missing_values_after_cleaning': int(data.isna().sum().sum()),
               'cleaning_note': 'Predictor missing values, if present, are imputed in the training pipeline; rows missing target/group/core numeric analysis fields are excluded.'}
    return data, summary


def descriptive_statistics(data: pd.DataFrame) -> dict[str, Any]:
    results = {}
    for col in NUMERIC_VARIABLES:
        values = pd.to_numeric(data[col], errors='coerce').dropna().to_numpy(dtype=float)
        if len(values) < 2:
            raise ValueError(f'At least two valid observations are required for {col}.')
        q1, q3 = np.percentile(values, [25, 75])
        iqr = float(q3 - q1)
        lower, upper = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
        variance = float(np.var(values, ddof=1))
        results[col] = {'count': int(len(values)), 'mean': float(np.mean(values)),
                        'median': float(np.median(values)), 'std_sample': float(np.std(values, ddof=1)),
                        'variance_sample': variance, 'min': float(np.min(values)),
                        'max': float(np.max(values)), 'range': float(np.ptp(values)),
                        'q1': float(q1), 'q3': float(q3), 'iqr': iqr,
                        'skewness': float(pd.Series(values).skew()),
                        'outlier_count_iqr': int(((values < lower) | (values > upper)).sum()),
                        'outlier_lower_bound': lower, 'outlier_upper_bound': upper}
    return results


def fit_and_evaluate(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    # G1/G2/G3 are removed from predictors to prevent grade leakage.
    X = data.drop(columns=['G1', 'G2', 'G3', 'passed'], errors='ignore')
    y = data['passed'].astype(int)
    counts = y.value_counts()
    if len(counts) < 2 or int(counts.min()) < 2:
        raise ValueError('The filtered subset needs at least two examples in each pass/fail class.')
    numeric = X.select_dtypes(include=['number']).columns.tolist()
    categorical = X.select_dtypes(exclude=['number']).columns.tolist()
    numeric_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')),
                              ('scaler', StandardScaler())])
    categorical_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                                  ('encoder', OneHotEncoder(handle_unknown='ignore'))])
    prep = ColumnTransformer([('numeric', numeric_pipe, numeric),
                              ('categorical', categorical_pipe, categorical)])
    model = Pipeline([('preprocessor', prep),
                      ('classifier', LogisticRegression(max_iter=1500, random_state=RANDOM_STATE))])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    predictions = pd.DataFrame({'sample_id': data.loc[X_test.index].index.astype(str),
        'predicted_probability': probabilities, 'true_label': y_test.to_numpy(),
        'predicted_label': predicted, 'model_group': 'Logistic Regression',
        'sex': data.loc[X_test.index, GROUP_COLUMN].to_numpy(),
        'age': data.loc[X_test.index, 'age'].to_numpy(),
        'studytime': data.loc[X_test.index, 'studytime'].to_numpy(),
        'absences': data.loc[X_test.index, 'absences'].to_numpy()})
    summary = {'train_records': int(len(X_train)), 'test_records': int(len(X_test)),
               'accuracy': float(accuracy_score(y_test, predicted)),
               'brier_score': float(brier_score_loss(y_test, probabilities)),
               'positive_class': 'Pass (G3 >= 10)', 'threshold': 0.5,
               'random_state': RANDOM_STATE}
    return predictions, summary


def calibration_metrics(predictions: pd.DataFrame, n_bins: int = 10) -> dict[str, Any]:
    p = predictions['predicted_probability'].to_numpy(float)
    y = predictions['true_label'].to_numpy(int)
    pred = predictions['predicted_label'].to_numpy(int)
    conf = np.where(pred == 1, p, 1-p)
    correct = (pred == y).astype(int)
    edges = np.linspace(0, 1, n_bins+1)
    bins, ece, errors = [], 0.0, []
    for i in range(n_bins):
        mask = (conf >= edges[i]) & ((conf <= edges[i+1]) if i == n_bins-1 else (conf < edges[i+1]))
        if mask.any():
            avg_conf, avg_acc = float(conf[mask].mean()), float(correct[mask].mean())
            gap = abs(avg_conf-avg_acc); count = int(mask.sum())
            ece += count/len(conf)*gap; errors.append(gap)
            bins.append({'lower': round(float(edges[i]),2), 'upper': round(float(edges[i+1]),2),
                         'confidence': avg_conf, 'accuracy': avg_acc, 'count': count, 'error': gap})
    group_rows=[]
    for group, part in predictions.groupby(GROUP_COLUMN):
        gp=part.predicted_probability.to_numpy(float); gy=part.true_label.to_numpy(int)
        gpred=part.predicted_label.to_numpy(int)
        gc=np.where(gpred==1,gp,1-gp)
        group_rows.append({'name': str(group), 'count': int(len(part)),
                           'average_confidence': float(gc.mean()),
                           'accuracy': float((gpred==gy).mean())})
    return {'ece': float(ece), 'mce': float(max(errors)) if errors else 0.0,
            'brier': float(np.mean((p-y)**2)), 'accuracy': float((pred==y).mean()),
            'average_confidence': float(conf.mean()), 'total_records': int(len(predictions)),
            'bins': bins, 'group_results': group_rows}


def correlation_results(data: pd.DataFrame) -> dict[str, Any]:
    corr = data[['age','studytime','absences','G3']].corr(method='pearson')
    return {'method': 'Pearson correlation', 'matrix': corr.round(4).to_dict()}


def _save_graphs(data: pd.DataFrame, predictions: pd.DataFrame, metrics: dict[str, Any]) -> list[str]:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    paths=[]
    # 1: histogram of final grades
    fig, ax = plt.subplots(figsize=(7,4)); ax.hist(data.G3, bins=np.arange(-.5,21.5,1), edgecolor='black')
    ax.set(title='Final Grade Distribution — Filtered School Subset', xlabel='Final grade G3 (0–20)', ylabel='Students')
    fig.tight_layout(); p=STATIC_DIR/'01_grade_distribution.png'; fig.savefig(p,dpi=160); plt.close(fig); paths.append(p.name)
    # 2: boxplot by sex
    fig, ax = plt.subplots(figsize=(6,4)); labels=[]; vals=[]
    for label, group in data.groupby('sex'):
        labels.append(str(label)); vals.append(group.G3.to_numpy())
    ax.boxplot(vals, tick_labels=labels); ax.set(title='Final Grades by Sex', xlabel='Sex group', ylabel='Final grade G3 (0–20)')
    fig.tight_layout(); p=STATIC_DIR/'02_grade_boxplot_by_sex.png'; fig.savefig(p,dpi=160); plt.close(fig); paths.append(p.name)
    # 3: reliability diagram
    fig, ax = plt.subplots(figsize=(6,4)); ax.plot([0,1],[0,1],'--',label='Perfect calibration')
    if metrics['bins']:
        ax.plot([b['confidence'] for b in metrics['bins']],[b['accuracy'] for b in metrics['bins']],marker='o',label='Observed bins')
    ax.set(xlim=(0,1),ylim=(0,1),title='Reliability Diagram',xlabel='Mean predicted confidence',ylabel='Observed accuracy'); ax.legend()
    fig.tight_layout(); p=STATIC_DIR/'03_reliability_diagram.png'; fig.savefig(p,dpi=160); plt.close(fig); paths.append(p.name)
    return paths


def _save_animation_html(metrics: dict[str, Any]) -> list[str]:
    ANIMATION_DIR.mkdir(parents=True, exist_ok=True)
    bins_json=json.dumps(metrics['bins']); groups_json=json.dumps(metrics['group_results'])
    template='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>__TITLE__</title><style>body{font:16px Arial;margin:2rem;color:#233047}canvas{width:100%;max-width:850px;border:1px solid #ddd}button{padding:.65rem 1rem;margin:.4rem}small{color:#667}</style><h1>__TITLE__</h1><p>__DESC__</p><canvas id="c" width="850" height="420"></canvas><p id="status">Ready</p><button onclick="play()">Play</button><button onclick="pause()">Pause</button><button onclick="restart()">Restart</button><script>const rows=__DATA__;let step=0,t=null;const c=document.getElementById('c'),x=c.getContext('2d');function draw(){x.clearRect(0,0,850,420);x.fillStyle='#233047';x.font='16px Arial';x.fillText('__XLABEL__',30,25);x.fillText('Frame '+step+' / '+rows.length,690,25);x.strokeStyle='#ccd';x.beginPath();x.moveTo(60,40);x.lineTo(60,360);x.lineTo(810,360);x.stroke();for(let i=0;i<step;i++){let r=rows[i],px=90+i*(700/Math.max(rows.length,1));let a=__AEXPR__,b=__BEXPR__;x.fillStyle='#294b83';x.fillRect(px,360-a*280,22,a*280);x.fillStyle='#d18a37';x.fillRect(px+25,360-b*280,22,b*280);x.fillStyle='#233047';x.font='12px Arial';x.fillText(String(__LABEL__),px-3,380)}}function play(){if(t)return;if(step>=rows.length)step=0;t=setInterval(()=>{step++;draw();if(step>=rows.length)pause()},850)}function pause(){if(t)clearInterval(t);t=null}function restart(){pause();step=0;draw()}draw();</script></html>'''
    paths=[]
    # Anim 1 confidence vs accuracy over confidence bins
    html=(template.replace('__TITLE__','Animation 1 — Confidence Calibration').replace('__DESC__','Each frame adds the next non-empty confidence bin. Blue = mean confidence; orange = observed accuracy. Scores use a fixed 0–1 scale.').replace('__DATA__',bins_json).replace('__XLABEL__','Confidence bins (in order)').replace('__AEXPR__','r.confidence').replace('__BEXPR__','r.accuracy').replace('__LABEL__','i+1'))
    p=ANIMATION_DIR/'01_confidence_calibration.html'; p.write_text(html,encoding='utf-8'); paths.append(p.name)
    # Anim 2 sex groups comparison
    html=(template.replace('__TITLE__','Animation 2 — Calibration by Sex Group').replace('__DESC__','Each frame adds one observed sex group from the filtered test set. Blue = mean top-class confidence; orange = accuracy. Group labels are categorical, not chronological.').replace('__DATA__',groups_json).replace('__XLABEL__','Sex groups (categorical)').replace('__AEXPR__','r.average_confidence').replace('__BEXPR__','r.accuracy').replace('__LABEL__','r.name'))
    p=ANIMATION_DIR/'02_group_comparison.html'; p.write_text(html,encoding='utf-8'); paths.append(p.name)
    return paths


def run_pipeline() -> dict[str, Any]:
    original, load_summary = load_dataset()
    filtered, filter_summary = apply_unique_filter(original)
    cleaned, clean_summary = clean_dataset(filtered)
    stats = descriptive_statistics(cleaned)
    correlations = correlation_results(cleaned)
    predictions, model_summary = fit_and_evaluate(cleaned)
    metrics = calibration_metrics(predictions)
    graph_files = _save_graphs(cleaned, predictions, metrics)
    animation_files = _save_animation_html(metrics)
    OUTPUT_DIR.mkdir(exist_ok=True); TABLE_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_DIR/'cleaned_filtered_data.csv', index=False)
    predictions.to_csv(OUTPUT_DIR/'test_predictions.csv', index=False)
    (TABLE_DIR/'analysis_results.json').write_text(json.dumps({'load':load_summary,'filter':filter_summary,'cleaning':clean_summary,'statistics':stats,'correlations':correlations,'model':model_summary,'calibration':metrics},indent=2),encoding='utf-8')
    return {'load':load_summary,'filter':filter_summary,'cleaning':clean_summary,
            'statistics':stats,'correlations':correlations,'model':model_summary,
            'metrics':metrics,'graph_files':graph_files,'animation_files':animation_files,
            'preview':cleaned.head(10).replace({np.nan: None}).to_dict(orient='records')}
