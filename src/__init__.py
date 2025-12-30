"""
Clustering-Based Under-Sampling for Class-Imbalanced Data

A machine learning package implementing clustering-based under-sampling techniques
to handle class imbalance in datasets.

Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

from .undersampling import (
    ClusteringBasedUnderSampler,
    RandomUnderSampler,
    compute_imbalance_ratio,
    print_class_distribution
)

from .preprocessing import (
    load_dataset,
    load_csv_dataset,
    split_features_labels,
    normalize_data,
    split_train_test,
    get_kfold_splits,
    separate_classes,
    prepare_dataset_for_weka,
    get_dataset_info,
    create_combined_dataset,
    save_train_test_split
)

from .evaluation import (
    calculate_metrics,
    calculate_specificity,
    calculate_g_mean,
    get_confusion_matrix_dict,
    print_evaluation_report,
    cross_validate_model,
    compare_methods,
    create_results_summary,
    ExperimentTracker
)

from .utils import (
    create_output_directory,
    save_experiment_config,
    load_experiment_config,
    get_timestamp,
    csv_to_arff,
    batch_convert_to_arff,
    list_available_datasets,
    print_dataset_summary,
    format_results_table,
    validate_dataset,
    ProgressLogger
)

__version__ = '1.0.0'
__author__ = 'Abdul Hady Akash, Md. Naimur Rahman, et al.'

__all__ = [
    'ClusteringBasedUnderSampler',
    'RandomUnderSampler',
    'compute_imbalance_ratio',
    'print_class_distribution',
    
    'load_dataset',
    'load_csv_dataset',
    'split_features_labels',
    'normalize_data',
    'split_train_test',
    'get_kfold_splits',
    'separate_classes',
    'prepare_dataset_for_weka',
    'get_dataset_info',
    'create_combined_dataset',
    'save_train_test_split',
    
    'calculate_metrics',
    'calculate_specificity',
    'calculate_g_mean',
    'get_confusion_matrix_dict',
    'print_evaluation_report',
    'cross_validate_model',
    'compare_methods',
    'create_results_summary',
    'ExperimentTracker',
    
    'create_output_directory',
    'save_experiment_config',
    'load_experiment_config',
    'get_timestamp',
    'csv_to_arff',
    'batch_convert_to_arff',
    'list_available_datasets',
    'print_dataset_summary',
    'format_results_table',
    'validate_dataset',
    'ProgressLogger'
]
