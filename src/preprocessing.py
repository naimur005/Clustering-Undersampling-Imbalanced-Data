"""
Data Preprocessing Module

This module provides utilities for loading, preprocessing, and normalizing
imbalanced datasets for the clustering-based under-sampling pipeline.

Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Union, Optional, List
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold


def load_dataset(filepath: str, 
                 positive_label: str = 'positive',
                 negative_label: str = 'negative') -> pd.DataFrame:
    """
    Load a dataset from KEEL format (.dat file).
    
    Parameters
    ----------
    filepath : str
        Path to the .dat file.
    positive_label : str
        Label string for positive class (default: 'positive').
    negative_label : str
        Label string for negative class (default: 'negative').
        
    Returns
    -------
    data : pd.DataFrame
        Loaded dataset with numeric class labels (1 for positive, 0 for negative).
    """
    data = pd.read_csv(filepath, header=0, sep=',', engine='python')
    
    data.columns = data.columns.str.strip()
    
    class_col = data.columns[-1]
    
    if data[class_col].dtype == object:
        data[class_col] = data[class_col].str.strip()
        data[class_col] = data[class_col].replace({positive_label: 1, negative_label: 0})
    
    return data


def load_csv_dataset(filepath: str) -> pd.DataFrame:
    """
    Load a dataset from CSV file.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
        
    Returns
    -------
    data : pd.DataFrame
        Loaded dataset.
    """
    return pd.read_csv(filepath)


def split_features_labels(data: pd.DataFrame, 
                          label_col: str = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split dataset into features and labels.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    label_col : str, optional
        Name of the label column. If None, uses the last column.
        
    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
    """
    if label_col is None:
        label_col = data.columns[-1]
    
    X = data.drop(columns=[label_col])
    y = data[label_col]
    
    return X, y


def normalize_data(X: Union[pd.DataFrame, np.ndarray], 
                   method: str = 'minmax',
                   scaler: Optional[object] = None) -> Tuple[Union[pd.DataFrame, np.ndarray], object]:
    """
    Normalize features using specified method.
    
    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    method : str
        Normalization method ('minmax' or 'standard').
    scaler : object, optional
        Pre-fitted scaler object. If None, a new scaler is fitted.
        
    Returns
    -------
    X_normalized : array-like
        Normalized feature matrix (same type as input).
    scaler : object
        Fitted scaler object.
    """
    is_dataframe = isinstance(X, pd.DataFrame)
    columns = X.columns if is_dataframe else None
    index = X.index if is_dataframe else None
    
    X_arr = X.values if is_dataframe else np.array(X)
    
    if scaler is None:
        if method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'standard':
            scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        X_normalized = scaler.fit_transform(X_arr)
    else:
        X_normalized = scaler.transform(X_arr)
    
    if is_dataframe:
        X_normalized = pd.DataFrame(X_normalized, columns=columns, index=index)
    
    return X_normalized, scaler


def split_train_test(X: pd.DataFrame, 
                     y: pd.Series,
                     test_size: float = 0.2,
                     random_state: int = 42,
                     stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and testing sets.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
    test_size : float
        Proportion of data for testing (default: 0.2).
    random_state : int
        Random state for reproducibility.
    stratify : bool
        Whether to use stratified split (preserves class distribution).
        
    Returns
    -------
    X_train, X_test, y_train, y_test : tuple
        Split data.
    """
    stratify_arr = y if stratify else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=stratify_arr
    )
    
    return X_train, X_test, y_train, y_test


def get_kfold_splits(X: pd.DataFrame, 
                     y: pd.Series,
                     n_splits: int = 5,
                     random_state: int = 42) -> List[Tuple]:
    """
    Generate k-fold cross-validation splits.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
    n_splits : int
        Number of folds.
    random_state : int
        Random state for reproducibility.
        
    Returns
    -------
    splits : list of tuples
        List of (train_idx, test_idx) tuples.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(X, y))


def separate_classes(X: pd.DataFrame, 
                     y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Separate majority and minority class samples.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
        
    Returns
    -------
    X_majority, X_minority, y_majority, y_minority : tuple
        Separated data by class.
    """
    class_counts = y.value_counts()
    majority_class = class_counts.idxmax()
    minority_class = class_counts.idxmin()
    
    majority_mask = y == majority_class
    minority_mask = y == minority_class
    
    X_majority = X[majority_mask]
    X_minority = X[minority_mask]
    y_majority = y[majority_mask]
    y_minority = y[minority_mask]
    
    return X_majority, X_minority, y_majority, y_minority


def prepare_dataset_for_weka(X: pd.DataFrame, 
                             y: pd.Series,
                             output_path: str,
                             relation_name: str = 'dataset') -> None:
    """
    Save dataset in ARFF format for Weka.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
    output_path : str
        Output file path (.arff).
    relation_name : str
        Name of the relation in ARFF file.
    """
    with open(output_path, 'w') as f:
        f.write(f"@relation {relation_name}\n\n")
        
        for col in X.columns:
            f.write(f"@attribute {col} real\n")
        
        unique_classes = sorted(y.unique())
        class_values = ','.join(map(str, unique_classes))
        f.write(f"@attribute class {{{class_values}}}\n\n")
        
        f.write("@data\n")
        
        for i in range(len(X)):
            row_values = ','.join(map(str, X.iloc[i].values))
            f.write(f"{row_values},{y.iloc[i]}\n")


def get_dataset_info(data: pd.DataFrame, 
                     label_col: str = None) -> dict:
    """
    Get information about a dataset.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    label_col : str, optional
        Name of the label column.
        
    Returns
    -------
    info : dict
        Dictionary containing dataset information.
    """
    if label_col is None:
        label_col = data.columns[-1]
    
    X, y = split_features_labels(data, label_col)
    
    class_counts = y.value_counts()
    majority_count = class_counts.max()
    minority_count = class_counts.min()
    
    return {
        'n_samples': len(data),
        'n_features': len(X.columns),
        'feature_names': list(X.columns),
        'class_column': label_col,
        'class_distribution': class_counts.to_dict(),
        'majority_count': majority_count,
        'minority_count': minority_count,
        'imbalance_ratio': majority_count / minority_count,
        'majority_percentage': (majority_count / len(data)) * 100,
        'minority_percentage': (minority_count / len(data)) * 100
    }


def create_combined_dataset(X: pd.DataFrame, 
                            y: pd.Series) -> pd.DataFrame:
    """
    Combine features and labels into a single DataFrame.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
        
    Returns
    -------
    data : pd.DataFrame
        Combined dataset.
    """
    data = X.copy()
    data['class'] = y.values
    return data


def save_train_test_split(X_train: pd.DataFrame, 
                          X_test: pd.DataFrame,
                          y_train: pd.Series, 
                          y_test: pd.Series,
                          output_dir: str,
                          include_id: bool = True) -> None:
    """
    Save train and test splits to CSV files.
    
    Parameters
    ----------
    X_train, X_test : pd.DataFrame
        Feature matrices.
    y_train, y_test : pd.Series
        Target labels.
    output_dir : str
        Output directory path.
    include_id : bool
        Whether to include ID column.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if include_id:
        X_train_out = X_train.copy()
        X_train_out.insert(0, 'ID', X_train.index)
        X_test_out = X_test.copy()
        X_test_out.insert(0, 'ID', X_test.index)
        
        y_train_out = pd.DataFrame({'ID': X_train.index, 'Class': y_train.values})
        y_test_out = pd.DataFrame({'ID': X_test.index, 'Class': y_test.values})
    else:
        X_train_out = X_train
        X_test_out = X_test
        y_train_out = pd.DataFrame({'Class': y_train.values})
        y_test_out = pd.DataFrame({'Class': y_test.values})
    
    X_train_out.to_csv(os.path.join(output_dir, 'Train_X.csv'), index=False)
    X_test_out.to_csv(os.path.join(output_dir, 'test_X.csv'), index=False)
    y_train_out.to_csv(os.path.join(output_dir, 'Train_y.csv'), index=False)
    y_test_out.to_csv(os.path.join(output_dir, 'test_y.csv'), index=False)
    
    train_combined = create_combined_dataset(X_train, y_train)
    test_combined = create_combined_dataset(X_test, y_test)
    
    train_combined.to_csv(os.path.join(output_dir, 'TrainSet.csv'), index=False)
    test_combined.to_csv(os.path.join(output_dir, 'TestSet.csv'), index=False)
