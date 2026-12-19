import numpy as np

def grouped_cv(values, groups):
    """Return {group: bias-corrected coefficient of variation or None}."""
    grouped = {}

    for value, label in zip(values, groups):
        if label not in grouped:
            grouped[label] = []
        grouped[label].append(value)

    dicti = {}
    for label, vals in grouped.items():
        mean = np.mean(vals)
        if len(vals) < 2 or mean == 0:
            dicti[label] = None
            continue
        s = np.std(vals, ddof=1)
        cv = (1+1/(4*len(vals))) * s / abs(mean)
        dicti[label] = cv

    return dicti