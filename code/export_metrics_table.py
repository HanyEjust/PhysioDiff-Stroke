"""Write All_classification_metrics.csv (every method on every dataset) from results.json.
Run from the results/ folder after compute_tables.py:  python ../code/export_metrics_table.py"""
import json, csv
R = json.load(open('results.json'))
cols = ['Dataset', 'Method', 'ROC-AUC', 'ROC-AUC SD', 'PR-AUC', 'PR-AUC SD', 'F1 (F1-opt thr)', 'F1 SD', 'Recall (F1-opt thr)',
        'Precision (F1-opt thr)', 'Sensitivity @80% sens', 'Specificity', 'Balanced acc', 'PPV', 'NPV', 'Brier', 'Cal slope',
        'Cal intercept', 'TP', 'FP', 'FN', 'TN']
with open('All_classification_metrics.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(cols)
    for ds in ['DF-1', 'NHANES', 'DF-2']:
        for name, m in R[ds]['methods'].items():
            c = m['conf']
            w.writerow([ds, name.replace(' (best effort)', ''), round(m['auc'][0], 3), round(m['auc'][1], 3), round(m['prauc'][0], 3), round(m['prauc'][1], 3),
                        round(m['f1'][0], 3), round(m['f1'][1], 3), round(m['rec'][0], 3), round(m['prec'][0], 3),
                        round(m['sens'][0], 3), round(m['spec'][0], 3), round(m['bacc'][0], 3), round(m['ppv'][0], 3),
                        round(m['npv'][0], 3), round(m['brier'], 3), round(m['cal_slope'], 3), round(m['cal_int'], 3),
                        c['TP'], c['FP'], c['FN'], c['TN']])
print('written All_classification_metrics.csv')
