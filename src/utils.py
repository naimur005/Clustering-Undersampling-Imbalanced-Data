"""
Utility Functions Module

This module provides miscellaneous utility functions for the
clustering-based under-sampling project.

Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Union, Optional
from datetime import datetime


def create_output_directory(base_dir: str, dataset_name: str) -> str:
    """
    Create output directory structure for a dataset.
    
    Parameters
    ----------
    base_dir : str
        Base output directory.
    dataset_name : str
        Name of the dataset.
        
    Returns
    -------
    output_dir : str
        Path to the created output directory.
    """
    output_dir = os.path.join(base_dir, dataset_name)
    
    subdirs = ['processed', 'weka', 'results']
    for subdir in subdirs:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
    
    return output_dir


def save_experiment_config(config: Dict, filepath: str) -> None:
    """
    Save experiment configuration to JSON file.
    
    Parameters
    ----------
    config : dict
        Configuration dictionary.
    filepath : str
        Output file path.
    """
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)


def load_experiment_config(filepath: str) -> Dict:
    """
    Load experiment configuration from JSON file.
    
    Parameters
    ----------
    filepath : str
        Input file path.
        
    Returns
    -------
    config : dict
        Configuration dictionary.
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def get_timestamp() -> str:
    """
    Get current timestamp string.
    
    Returns
    -------
    timestamp : str
        Formatted timestamp string.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def csv_to_arff(input_path: str, 
                output_path: str, 
                relation_name: str = 'dataset',
                class_col: str = 'class') -> None:
    """
    Convert CSV file to ARFF format for Weka.
    
    Parameters
    ----------
    input_path : str
        Path to input CSV file.
    output_path : str
        Path to output ARFF file.
    relation_name : str
        Name of the relation in ARFF file.
    class_col : str
        Name of the class column.
    """
    df = pd.read_csv(input_path)
    
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    with open(output_path, 'w') as f:

        f.write(f"@relation {relation_name}\n\n")
        
        for col in df.columns:
            if col == class_col:
                unique_classes = sorted(df[col].unique())
                class_values = ','.join(map(str, unique_classes))
                f.write(f"@attribute {col} {{{class_values}}}\n")
            else:
                f.write(f"@attribute {col} real\n")
        
        f.write("\n@data\n")
        
        for i in range(len(df)):
            row_values = ','.join(map(str, df.iloc[i].values))
            f.write(f"{row_values}\n")


def batch_convert_to_arff(input_dir: str, 
                          output_dir: str,
                          relation_name: str = 'dataset') -> None:
    """
    Convert all CSV files in a directory to ARFF format.
    
    Parameters
    ----------
    input_dir : str
        Input directory containing CSV files.
    output_dir : str
        Output directory for ARFF files.
    relation_name : str
        Base name for relations.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in os.listdir(input_dir):
        if filename.endswith('.csv'):
            input_path = os.path.join(input_dir, filename)
            output_filename = filename.replace('.csv', '.arff')
            output_path = os.path.join(output_dir, output_filename)
            
            csv_to_arff(input_path, output_path, relation_name)
            print(f"Converted: {filename} -> {output_filename}")


def list_available_datasets(data_dir: str, 
                           extension: str = '.dat') -> List[str]:
    """
    List available datasets in a directory.
    
    Parameters
    ----------
    data_dir : str
        Directory containing datasets.
    extension : str
        File extension to look for.
        
    Returns
    -------
    datasets : list
        List of dataset names (without extension).
    """
    datasets = []
    for filename in os.listdir(data_dir):
        if filename.endswith(extension):
            datasets.append(filename.replace(extension, ''))
    return sorted(datasets)


def print_dataset_summary(datasets_info: List[Dict]) -> None:
    """
    Print summary table of datasets.
    
    Parameters
    ----------
    datasets_info : list
        List of dataset information dictionaries.
    """
    print("\n" + "="*80)
    print(f"{'Dataset Summary':^80}")
    print("="*80)
    print(f"{'Dataset':<15} {'Samples':>10} {'Features':>10} {'IR':>10} {'Min%':>10} {'Maj%':>10}")
    print("-"*80)
    
    for info in datasets_info:
        print(f"{info['name']:<15} {info['n_samples']:>10} {info['n_features']:>10} "
              f"{info['imbalance_ratio']:>10.2f} {info['minority_percentage']:>9.2f}% "
              f"{info['majority_percentage']:>9.2f}%")
    
    print("="*80 + "\n")


def format_results_table(results: pd.DataFrame,
                         decimal_places: int = 4) -> str:
    """
    Format results DataFrame as a nice table string.
    
    Parameters
    ----------
    results : pd.DataFrame
        Results DataFrame.
    decimal_places : int
        Number of decimal places for numeric columns.
        
    Returns
    -------
    table : str
        Formatted table string.
    """
    numeric_cols = results.select_dtypes(include=[np.number]).columns
    results_formatted = results.copy()
    results_formatted[numeric_cols] = results_formatted[numeric_cols].round(decimal_places)
    
    return results_formatted.to_string(index=False)


def validate_dataset(data: pd.DataFrame) -> Dict:
    """
    Validate a dataset and return any issues found.
    
    Parameters
    ----------
    data : pd.DataFrame
        Dataset to validate.
        
    Returns
    -------
    validation : dict
        Validation results.
    """
    issues = []
    
    missing = data.isnull().sum()
    if missing.any():
        issues.append(f"Missing values found: {missing[missing > 0].to_dict()}")
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    inf_counts = np.isinf(data[numeric_cols]).sum()
    if inf_counts.any():
        issues.append(f"Infinite values found: {inf_counts[inf_counts > 0].to_dict()}")
    
    class_col = data.columns[-1]
    unique_classes = data[class_col].nunique()
    if unique_classes != 2:
        issues.append(f"Expected 2 classes, found {unique_classes}")
    
    return {
        'is_valid': len(issues) == 0,
        'issues': issues,
        'n_samples': len(data),
        'n_features': len(data.columns) - 1,
        'class_distribution': data[class_col].value_counts().to_dict()
    }


class ProgressLogger:
    """
    Simple progress logger for experiments.
    """
    
    def __init__(self, total: int, prefix: str = "Progress"):
        self.total = total
        self.current = 0
        self.prefix = prefix
        
    def update(self, message: str = "") -> None:
        """
        Update progress.
        
        Parameters
        ----------
        message : str
            Optional message to display.
        """
        self.current += 1
        percentage = (self.current / self.total) * 100
        print(f"\r{self.prefix}: {self.current}/{self.total} ({percentage:.1f}%) {message}", 
              end="", flush=True)
        
        if self.current == self.total:
            print() 
            
    def reset(self) -> None:
        """Reset the progress counter."""
        self.current = 0
