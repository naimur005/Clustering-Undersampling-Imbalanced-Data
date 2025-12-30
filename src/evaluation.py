"""
Model Evaluation Module

This module provides utilities for evaluating classification models on
imbalanced datasets, including specialized metrics for imbalanced learning.

Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold


def calculate_metrics(y_true: np.ndarray, 
                      y_pred: np.ndarray,
                      y_prob: Optional[np.ndarray] = None) -> Dict:
    """
    Calculate comprehensive classification metrics.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    y_prob : array-like, optional
        Predicted probabilities for positive class.
        
    Returns
    -------
    metrics : dict
        Dictionary containing all metrics.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'specificity': calculate_specificity(y_true, y_pred),
        'g_mean': calculate_g_mean(y_true, y_pred)
    }
    
    if y_prob is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
            metrics['auc_pr'] = average_precision_score(y_true, y_prob)
        except ValueError:
            metrics['auc_roc'] = np.nan
            metrics['auc_pr'] = np.nan
    
    return metrics


def calculate_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate specificity (true negative rate).
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
        
    Returns
    -------
    specificity : float
        Specificity score.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    if (tn + fp) == 0:
        return 0.0
    return tn / (tn + fp)


def calculate_g_mean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate geometric mean (G-Mean).
    
    G-Mean is the geometric mean of sensitivity (recall) and specificity,
    commonly used for imbalanced datasets.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
        
    Returns
    -------
    g_mean : float
        G-Mean score.
    """
    sensitivity = recall_score(y_true, y_pred, zero_division=0)
    specificity = calculate_specificity(y_true, y_pred)
    return np.sqrt(sensitivity * specificity)


def get_confusion_matrix_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Get confusion matrix as a dictionary.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
        
    Returns
    -------
    cm_dict : dict
        Dictionary with TP, TN, FP, FN values.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn
    }


def print_evaluation_report(y_true: np.ndarray, 
                           y_pred: np.ndarray,
                           y_prob: Optional[np.ndarray] = None,
                           title: str = "Evaluation Report") -> None:
    """
    Print a comprehensive evaluation report.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    y_prob : array-like, optional
        Predicted probabilities.
    title : str
        Report title.
    """
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    cm_dict = get_confusion_matrix_dict(y_true, y_pred)
    
    print("\nConfusion Matrix:")
    print(f"  True Positives:  {cm_dict['true_positives']:5d}")
    print(f"  True Negatives:  {cm_dict['true_negatives']:5d}")
    print(f"  False Positives: {cm_dict['false_positives']:5d}")
    print(f"  False Negatives: {cm_dict['false_negatives']:5d}")
    
    print("\nClassification Metrics:")
    print(f"  Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  Recall:      {metrics['recall']:.4f}")
    print(f"  F1-Score:    {metrics['f1_score']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  G-Mean:      {metrics['g_mean']:.4f}")
    
    if 'auc_roc' in metrics and not np.isnan(metrics['auc_roc']):
        print(f"  AUC-ROC:     {metrics['auc_roc']:.4f}")
        print(f"  AUC-PR:      {metrics['auc_pr']:.4f}")
    
    print(f"{'='*60}\n")


def cross_validate_model(model, 
                         X: np.ndarray, 
                         y: np.ndarray,
                         cv: int = 5,
                         scoring: str = 'accuracy') -> Dict:
    """
    Perform cross-validation on a model.
    
    Parameters
    ----------
    model : sklearn estimator
        Model to evaluate.
    X : array-like
        Feature matrix.
    y : array-like
        Target labels.
    cv : int
        Number of folds.
    scoring : str
        Scoring metric.
        
    Returns
    -------
    results : dict
        Cross-validation results.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring)
    
    return {
        'scores': scores,
        'mean': scores.mean(),
        'std': scores.std(),
        'min': scores.min(),
        'max': scores.max()
    }


def compare_methods(results_proposed: Dict, 
                    results_random: Dict,
                    metric: str = 'accuracy') -> pd.DataFrame:
    """
    Compare proposed method with random under-sampling.
    
    Parameters
    ----------
    results_proposed : dict
        Results from proposed method.
    results_random : dict
        Results from random under-sampling.
    metric : str
        Metric to compare.
        
    Returns
    -------
    comparison : pd.DataFrame
        Comparison table.
    """
    data = {
        'Method': ['Proposed', 'Random'],
        metric.capitalize(): [results_proposed[metric], results_random[metric]],
        'Improvement': ['-', f"{((results_proposed[metric] - results_random[metric]) / results_random[metric]) * 100:.2f}%"]
    }
    return pd.DataFrame(data)


def create_results_summary(datasets: List[str],
                           results: Dict[str, Dict]) -> pd.DataFrame:
    """
    Create a summary table of results across datasets.
    
    Parameters
    ----------
    datasets : list
        List of dataset names.
    results : dict
        Dictionary mapping dataset names to results.
        
    Returns
    -------
    summary : pd.DataFrame
        Summary table.
    """
    rows = []
    for dataset in datasets:
        if dataset in results:
            row = {'Dataset': dataset}
            row.update(results[dataset])
            rows.append(row)
    
    return pd.DataFrame(rows)


class ExperimentTracker:
    """
    Track and store experiment results.
    
    This class helps organize results from multiple experiments
    with different datasets and methods.
    """
    
    def __init__(self):
        self.results = []
        
    def add_result(self, 
                   dataset: str,
                   method: str,
                   classifier: str,
                   metrics: Dict) -> None:
        """
        Add an experiment result.
        
        Parameters
        ----------
        dataset : str
            Dataset name.
        method : str
            Sampling method name.
        classifier : str
            Classifier name.
        metrics : dict
            Evaluation metrics.
        """
        result = {
            'dataset': dataset,
            'method': method,
            'classifier': classifier,
            **metrics
        }
        self.results.append(result)
        
    def get_summary(self) -> pd.DataFrame:
        """
        Get summary of all results.
        
        Returns
        -------
        summary : pd.DataFrame
            Summary table of all results.
        """
        return pd.DataFrame(self.results)
    
    def get_method_comparison(self, metric: str = 'accuracy') -> pd.DataFrame:
        """
        Compare methods across all datasets.
        
        Parameters
        ----------
        metric : str
            Metric to compare.
            
        Returns
        -------
        comparison : pd.DataFrame
            Pivot table comparing methods.
        """
        df = self.get_summary()
        return df.pivot_table(
            values=metric,
            index='dataset',
            columns=['method', 'classifier'],
            aggfunc='mean'
        )
    
    def save_results(self, filepath: str) -> None:
        """
        Save results to CSV file.
        
        Parameters
        ----------
        filepath : str
            Output file path.
        """
        self.get_summary().to_csv(filepath, index=False)
        
    def load_results(self, filepath: str) -> None:
        """
        Load results from CSV file.
        
        Parameters
        ----------
        filepath : str
            Input file path.
        """
        df = pd.read_csv(filepath)
        self.results = df.to_dict('records')
