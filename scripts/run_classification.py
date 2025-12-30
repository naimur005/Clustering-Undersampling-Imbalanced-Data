#!/usr/bin/env python3
"""
Classification Script for Imbalanced Data

This script performs classification using multiple classifiers on the
under-sampled data, replacing the need for Weka.

Classifiers:
- Naive Bayes
- Random Tree (Decision Tree)
- AdaBoost

Usage:
    python run_classification.py --dataset yeast3
    python run_classification.py --all
    python run_classification.py --all --output results/

Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from src.undersampling import ClusteringBasedUnderSampler, RandomUnderSampler, print_class_distribution
from src.preprocessing import (
    load_dataset, split_features_labels, normalize_data,
    split_train_test, get_dataset_info
)
from src.evaluation import calculate_metrics, calculate_g_mean

warnings.filterwarnings('ignore')

DATASETS = [
    'abalone19', 'iris0', 'page-blocks0', 'segment0', 'vehicle1',
    'vowel0', 'yeast1', 'yeast3', 'yeast5', 'yeast6'
]


def get_classifiers():
    """
    Get dictionary of classifiers matching those used in Weka.
    
    Returns
    -------
    classifiers : dict
        Dictionary of classifier name -> classifier object
    """
    return {
        'NaiveBayes': GaussianNB(),
        'RandomTree': DecisionTreeClassifier(random_state=42),
        'AdaBoostM1': AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=50,
            random_state=42,
            algorithm='SAMME'
        )
    }


def run_classification(dataset_name: str,
                       data_dir: str,
                       output_dir: str = None,
                       test_size: float = 0.2,
                       random_state: int = 42,
                       verbose: bool = True) -> dict:
    """
    Run complete classification pipeline on a dataset.
    
    Parameters
    ----------
    dataset_name : str
        Name of the dataset.
    data_dir : str
        Directory containing raw data files.
    output_dir : str, optional
        Directory for output results.
    test_size : float
        Test set proportion.
    random_state : int
        Random state for reproducibility.
    verbose : bool
        Print progress.
        
    Returns
    -------
    results : dict
        Classification results for all methods and classifiers.
    """
    if verbose:
        print(f"\n{'='*70}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*70}")
    
    data_path = os.path.join(data_dir, f"{dataset_name}.dat")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    
    data = load_dataset(data_path)
    info = get_dataset_info(data)
    
    if verbose:
        print(f"\nDataset Info:")
        print(f"  Samples: {info['n_samples']}")
        print(f"  Features: {info['n_features']}")
        print(f"  Imbalance Ratio: {info['imbalance_ratio']:.2f}")
        print(f"  Minority: {info['minority_percentage']:.2f}%")
        print(f"  Majority: {info['majority_percentage']:.2f}%")
    
    X, y = split_features_labels(data)
    
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=test_size, random_state=random_state
    )
    
    if verbose:
        print(f"\nTrain/Test Split:")
        print(f"  Training: {len(X_train)} samples")
        print(f"  Testing: {len(X_test)} samples")
    
    X_train_norm, scaler = normalize_data(X_train, method='minmax')
    X_test_norm, _ = normalize_data(X_test, method='minmax', scaler=scaler)
    
    proposed_sampler = ClusteringBasedUnderSampler(random_state=random_state)
    X_train_proposed, y_train_proposed = proposed_sampler.fit_resample(X_train_norm, y_train)

    random_sampler = RandomUnderSampler(random_state=random_state)
    X_train_random, y_train_random = random_sampler.fit_resample(X_train_norm, y_train)
    
    if verbose:
        print(f"\nAfter Under-Sampling:")
        print(f"  Proposed method: {len(X_train_proposed)} samples (balanced)")
        print(f"  Random method: {len(X_train_random)} samples (balanced)")
    
    results = {
        'dataset': dataset_name,
        'n_samples': info['n_samples'],
        'n_features': info['n_features'],
        'imbalance_ratio': info['imbalance_ratio'],
        'proposed': {},
        'random': {}
    }
    
    sampling_methods = {
        'proposed': (X_train_proposed, y_train_proposed),
        'random': (X_train_random, y_train_random)
    }
    
    if verbose:
        print(f"\n{'-'*70}")
        print("Classification Results")
        print(f"{'-'*70}")
        print(f"{'Method':<12} {'Classifier':<15} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'G-Mean':>10}")
        print(f"{'-'*70}")
    
    for method_name, (X_train_sampled, y_train_sampled) in sampling_methods.items():
        classifiers = get_classifiers()
        
        for clf_name, clf in classifiers.items():

            clf.fit(X_train_sampled, y_train_sampled)
            
            y_pred = clf.predict(X_test_norm)
            
            metrics = calculate_metrics(y_test.values, y_pred)
            
            results[method_name][clf_name] = {
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'f1_score': metrics['f1_score'],
                'g_mean': metrics['g_mean'],
                'specificity': metrics['specificity']
            }
            
            if verbose:
                method_display = "Proposed" if method_name == "proposed" else "Random"
                print(f"{method_display:<12} {clf_name:<15} {metrics['accuracy']*100:>9.2f}% {metrics['precision']:>10.4f} {metrics['recall']:>10.4f} {metrics['f1_score']:>10.4f} {metrics['g_mean']:>10.4f}")
    
    return results


def create_results_dataframe(all_results: list) -> pd.DataFrame:
    """
    Create a summary DataFrame from all results.
    
    Parameters
    ----------
    all_results : list
        List of result dictionaries.
        
    Returns
    -------
    df : pd.DataFrame
        Summary DataFrame.
    """
    rows = []
    
    for result in all_results:
        dataset = result['dataset']
        ir = result['imbalance_ratio']
        
        for method in ['proposed', 'random']:
            for clf_name, metrics in result[method].items():
                rows.append({
                    'Dataset': dataset,
                    'IR': ir,
                    'Method': 'Proposed' if method == 'proposed' else 'Random',
                    'Classifier': clf_name,
                    'Accuracy (%)': metrics['accuracy'] * 100,
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1_score'],
                    'G-Mean': metrics['g_mean']
                })
    
    return pd.DataFrame(rows)


def create_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a comparison table matching the paper's Figure 3.
    
    Parameters
    ----------
    df : pd.DataFrame
        Results DataFrame.
        
    Returns
    -------
    comparison : pd.DataFrame
        Comparison table.
    """
    pivot = df.pivot_table(
        values='Accuracy (%)',
        index='Dataset',
        columns=['Method', 'Classifier'],
        aggfunc='mean'
    )
    
    return pivot


def print_summary_statistics(df: pd.DataFrame) -> None:
    """
    Print summary statistics matching the paper's results.
    
    Parameters
    ----------
    df : pd.DataFrame
        Results DataFrame.
    """
    print("\n" + "="*70)
    print("SUMMARY STATISTICS (Average Accuracy %)")
    print("="*70)

    summary = df.groupby(['Method', 'Classifier'])['Accuracy (%)'].mean()
    
    print(f"\n{'Method':<12} {'Classifier':<15} {'Avg Accuracy (%)':>18}")
    print("-"*50)
    
    for (method, clf), acc in summary.items():
        print(f"{method:<12} {clf:<15} {acc:>17.4f}%")

    print("\n" + "-"*70)
    print("Comparison with Paper Results (Table from Section V):")
    print("-"*70)
    print("""
    Paper Results:
    - Proposed Method:  NaiveBayes=79.63%, RandomTree=68.71%, AdaBoost=77.00%
    - Random Method:    NaiveBayes=72.84%, RandomTree=85.31%, AdaBoost=85.55%
    
    Note: Small differences may occur due to:
    - Random seed variations
    - Slight implementation differences between Weka and scikit-learn
    """)


def save_results(df: pd.DataFrame, output_dir: str) -> None:
    """
    Save results to CSV files.
    
    Parameters
    ----------
    df : pd.DataFrame
        Results DataFrame.
    output_dir : str
        Output directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    detailed_path = os.path.join(output_dir, f'classification_results_{timestamp}.csv')
    df.to_csv(detailed_path, index=False)
    print(f"\nDetailed results saved to: {detailed_path}")
    
    summary = df.groupby(['Method', 'Classifier']).agg({
        'Accuracy (%)': ['mean', 'std'],
        'Precision': ['mean', 'std'],
        'Recall': ['mean', 'std'],
        'F1-Score': ['mean', 'std'],
        'G-Mean': ['mean', 'std']
    }).round(4)
    
    summary_path = os.path.join(output_dir, f'classification_summary_{timestamp}.csv')
    summary.to_csv(summary_path)
    print(f"Summary saved to: {summary_path}")
    
    comparison = df.pivot_table(
        values='Accuracy (%)',
        index='Dataset',
        columns=['Method', 'Classifier'],
        aggfunc='mean'
    ).round(2)
    
    comparison_path = os.path.join(output_dir, f'comparison_table_{timestamp}.csv')
    comparison.to_csv(comparison_path)
    print(f"Comparison table saved to: {comparison_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run classification on imbalanced datasets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_classification.py --dataset yeast3
  python run_classification.py --all
  python run_classification.py --all --output results/
        """
    )
    
    parser.add_argument(
        '--dataset', type=str, default=None,
        help='Name of dataset to classify'
    )
    parser.add_argument(
        '--all', action='store_true',
        help='Run on all datasets'
    )
    parser.add_argument(
        '--data-dir', type=str, default='data/raw',
        help='Directory containing raw data files'
    )
    parser.add_argument(
        '--output', type=str, default='results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--test-size', type=float, default=0.2,
        help='Test set proportion (default: 0.2)'
    )
    parser.add_argument(
        '--random-state', type=int, default=42,
        help='Random state (default: 42)'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Minimal output'
    )
    
    args = parser.parse_args()
    
    if not args.all and args.dataset is None:
        parser.error("Either --dataset or --all must be specified")
    
    if args.all:
        datasets = DATASETS
    else:
        datasets = [args.dataset]
    
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory not found: {args.data_dir}")
        print("Please ensure the data/raw/ folder contains the .dat files")
        sys.exit(1)
    
    print("\n" + "#"*70)
    print("#" + " "*20 + "CLASSIFICATION RESULTS" + " "*26 + "#")
    print("#" + " "*10 + "Clustering-Based Under-Sampling Project" + " "*19 + "#")
    print("#"*70)
    print(f"\nDatasets to process: {len(datasets)}")
    print(f"Classifiers: NaiveBayes, RandomTree, AdaBoostM1")
    print(f"Methods: Proposed (Clustering-Based) vs Random Under-Sampling")

    all_results = []
    
    for dataset in datasets:
        try:
            result = run_classification(
                dataset_name=dataset,
                data_dir=args.data_dir,
                output_dir=args.output,
                test_size=args.test_size,
                random_state=args.random_state,
                verbose=not args.quiet
            )
            all_results.append(result)
            
        except FileNotFoundError as e:
            print(f"\n⚠ Warning: {e}")
            continue
        except Exception as e:
            print(f"\n✗ Error processing {dataset}: {e}")
            continue

    if all_results:
        df = create_results_dataframe(all_results)
        
        print_summary_statistics(df)
        
        save_results(df, args.output)
        
        print("\n" + "#"*70)
        print("#" + " "*22 + "COMPLETE!" + " "*37 + "#")
        print("#"*70 + "\n")


if __name__ == '__main__':
    main()
