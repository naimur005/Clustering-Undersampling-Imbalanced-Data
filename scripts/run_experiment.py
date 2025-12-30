#!/usr/bin/env python3
"""
Run Complete Experiment Pipeline

This script runs the complete clustering-based under-sampling experiment
on one or all available datasets.

Usage:
    python run_experiment.py --all                    # Run on all datasets
    python run_experiment.py --dataset yeast3         # Run on specific dataset
    python run_experiment.py --dataset iris0 --cv 10  # With 10-fold CV

Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.undersampling import ClusteringBasedUnderSampler, RandomUnderSampler, print_class_distribution
from src.preprocessing import (
    load_dataset, split_features_labels, normalize_data,
    split_train_test, prepare_dataset_for_weka, get_dataset_info,
    save_train_test_split, create_combined_dataset
)
from src.evaluation import (
    calculate_metrics, print_evaluation_report, ExperimentTracker
)
from src.utils import (
    create_output_directory, csv_to_arff, get_timestamp,
    save_experiment_config, list_available_datasets
)

warnings.filterwarnings('ignore')

DATASETS = [
    'abalone19', 'iris0', 'page-blocks0', 'segment0', 'vehicle1',
    'vowel0', 'yeast1', 'yeast3', 'yeast5', 'yeast6'
]


def run_experiment(dataset_name: str,
                   data_dir: str,
                   output_dir: str,
                   test_size: float = 0.2,
                   random_state: int = 42,
                   normalize: bool = True,
                   verbose: bool = True) -> dict:
    """
    Run the complete experiment pipeline on a single dataset.
    
    Parameters
    ----------
    dataset_name : str
        Name of the dataset (without extension).
    data_dir : str
        Directory containing the raw data files.
    output_dir : str
        Directory for output files.
    test_size : float
        Proportion of data for testing.
    random_state : int
        Random state for reproducibility.
    normalize : bool
        Whether to normalize data.
    verbose : bool
        Whether to print progress.
        
    Returns
    -------
    results : dict
        Experiment results.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Processing Dataset: {dataset_name}")
        print(f"{'='*60}")
    
    dataset_output_dir = create_output_directory(output_dir, dataset_name)
    processed_dir = os.path.join(dataset_output_dir, 'processed')
    weka_dir = os.path.join(dataset_output_dir, 'weka')
    
    data_path = os.path.join(data_dir, f"{dataset_name}.dat")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    
    data = load_dataset(data_path)
    if verbose:
        info = get_dataset_info(data)
        print(f"\nDataset Info:")
        print(f"  Samples: {info['n_samples']}")
        print(f"  Features: {info['n_features']}")
        print(f"  Imbalance Ratio: {info['imbalance_ratio']:.2f}")
 
    X, y = split_features_labels(data)
    
    if verbose:
        print_class_distribution(y, "Original Class Distribution")
    
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=test_size, random_state=random_state
    )
    
    if verbose:
        print(f"\nTrain-Test Split:")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Testing samples: {len(X_test)}")
    
    if normalize:
        X_train_norm, scaler = normalize_data(X_train, method='minmax')
        X_test_norm, _ = normalize_data(X_test, method='minmax', scaler=scaler)
    else:
        X_train_norm = X_train
        X_test_norm = X_test
    
    sampler_proposed = ClusteringBasedUnderSampler(random_state=random_state)
    X_train_resampled, y_train_resampled = sampler_proposed.fit_resample(X_train_norm, y_train)
    
    if verbose:
        print_class_distribution(y_train_resampled, "After Clustering-Based Under-Sampling")
        stats = sampler_proposed.get_sampling_stats()
        print(f"\n  Mean distance to centroid: {stats['mean_distance']:.4f}")

    sampler_random = RandomUnderSampler(random_state=random_state)
    X_train_random, y_train_random = sampler_random.fit_resample(X_train_norm, y_train)
    
    if verbose:
        print("\nSaving processed data...")
    
    under_sampled = create_combined_dataset(X_train_resampled, y_train_resampled)
    under_sampled.to_csv(os.path.join(processed_dir, 'Under_sampled.csv'), index=False)
    
    train_combined = create_combined_dataset(X_train_norm, y_train)
    test_combined = create_combined_dataset(X_test_norm, y_test)
    train_combined.to_csv(os.path.join(processed_dir, 'TrainSet.csv'), index=False)
    test_combined.to_csv(os.path.join(processed_dir, 'TestSet.csv'), index=False)

    random_sampled = create_combined_dataset(X_train_random, y_train_random)
    random_sampled.to_csv(os.path.join(processed_dir, 'Random_sampled.csv'), index=False)
    
    if verbose:
        print("Converting to ARFF format...")
    
    csv_to_arff(
        os.path.join(processed_dir, 'Under_sampled.csv'),
        os.path.join(weka_dir, 'Under_sampled.arff'),
        relation_name=dataset_name
    )
    csv_to_arff(
        os.path.join(processed_dir, 'TrainSet.csv'),
        os.path.join(weka_dir, 'TrainSet.arff'),
        relation_name=dataset_name
    )
    csv_to_arff(
        os.path.join(processed_dir, 'TestSet.csv'),
        os.path.join(weka_dir, 'TestSet.arff'),
        relation_name=dataset_name
    )
    
    results = {
        'dataset': dataset_name,
        'n_samples_original': len(data),
        'n_features': info['n_features'],
        'imbalance_ratio': info['imbalance_ratio'],
        'n_samples_train': len(X_train),
        'n_samples_test': len(X_test),
        'n_samples_resampled': len(X_train_resampled),
        'mean_distance': sampler_proposed.get_sampling_stats()['mean_distance']
    }
    
    if verbose:
        print(f"\n✓ Dataset {dataset_name} processed successfully!")
        print(f"  Output directory: {dataset_output_dir}")
    
    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run Clustering-Based Under-Sampling Experiment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_experiment.py --all
  python run_experiment.py --dataset yeast3
  python run_experiment.py --dataset iris0 --no-normalize
        """
    )
    
    parser.add_argument(
        '--dataset', type=str, default=None,
        help='Name of dataset to process (without extension)'
    )
    parser.add_argument(
        '--all', action='store_true',
        help='Process all available datasets'
    )
    parser.add_argument(
        '--data-dir', type=str, default='data/raw',
        help='Directory containing raw data files'
    )
    parser.add_argument(
        '--output-dir', type=str, default='output',
        help='Directory for output files'
    )
    parser.add_argument(
        '--test-size', type=float, default=0.2,
        help='Proportion of data for testing (default: 0.2)'
    )
    parser.add_argument(
        '--random-state', type=int, default=42,
        help='Random state for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--no-normalize', action='store_true',
        help='Disable data normalization'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress verbose output'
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
        print(f"Please create the directory and add dataset files.")
        sys.exit(1)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    all_results = []
    tracker = ExperimentTracker()
    
    print(f"\n{'#'*60}")
    print(f"{'Clustering-Based Under-Sampling Experiment':^60}")
    print(f"{'#'*60}")
    print(f"\nDatasets to process: {len(datasets)}")
    print(f"Output directory: {args.output_dir}")
    
    for dataset in datasets:
        try:
            results = run_experiment(
                dataset_name=dataset,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                test_size=args.test_size,
                random_state=args.random_state,
                normalize=not args.no_normalize,
                verbose=not args.quiet
            )
            all_results.append(results)
            
        except FileNotFoundError as e:
            print(f"\n⚠ Warning: {e}")
            continue
        except Exception as e:
            print(f"\n✗ Error processing {dataset}: {e}")
            continue
    
    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_path = os.path.join(args.output_dir, 'experiment_summary.csv')
        summary_df.to_csv(summary_path, index=False)
        
        print(f"\n{'='*60}")
        print("Experiment Summary")
        print(f"{'='*60}")
        print(summary_df.to_string(index=False))
        print(f"\nSummary saved to: {summary_path}")
    
    config = {
        'timestamp': get_timestamp(),
        'datasets': datasets,
        'test_size': args.test_size,
        'random_state': args.random_state,
        'normalize': not args.no_normalize
    }
    config_path = os.path.join(args.output_dir, 'experiment_config.json')
    save_experiment_config(config, config_path)
    
    print(f"\n{'#'*60}")
    print(f"{'Experiment Complete!':^60}")
    print(f"{'#'*60}\n")


if __name__ == '__main__':
    main()
