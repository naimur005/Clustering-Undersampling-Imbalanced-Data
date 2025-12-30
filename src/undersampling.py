"""
Clustering-Based Under-Sampling Module

This module implements the clustering-based under-sampling algorithm for handling
class-imbalanced datasets. The algorithm selects representative samples from the
majority class based on their distance to the class centroid.

Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

import numpy as np
import pandas as pd
from typing import Tuple, Union, Optional
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class ClusteringBasedUnderSampler:
    """
    Clustering-based under-sampling for imbalanced datasets.
    
    This class implements an under-sampling strategy that selects representative
    samples from the majority class based on their distance to the class centroid.
    Samples closest to the mean distance are selected, preserving the distribution
    characteristics of the majority class.
    
    Parameters
    ----------
    random_state : int, optional (default=None)
        Random state for reproducibility.
    
    Attributes
    ----------
    majority_label_ : int
        Label of the majority class.
    minority_label_ : int
        Label of the minority class.
    centroid_ : np.ndarray
        Centroid of the majority class.
    mean_distance_ : float
        Mean distance from majority samples to centroid.
    
    Examples
    --------
    >>> from src.undersampling import ClusteringBasedUnderSampler
    >>> import pandas as pd
    >>> 
    >>> # Create sample imbalanced data
    >>> X = pd.DataFrame({'f1': [1, 2, 3, 4, 5, 6], 'f2': [2, 3, 4, 5, 6, 7]})
    >>> y = pd.Series([0, 0, 0, 0, 1, 1])
    >>> 
    >>> sampler = ClusteringBasedUnderSampler()
    >>> X_resampled, y_resampled = sampler.fit_resample(X, y)
    """
    
    def __init__(self, random_state: Optional[int] = None):
        self.random_state = random_state
        self.majority_label_ = None
        self.minority_label_ = None
        self.centroid_ = None
        self.mean_distance_ = None
        
    def fit(self, X: Union[pd.DataFrame, np.ndarray], 
            y: Union[pd.Series, np.ndarray]) -> 'ClusteringBasedUnderSampler':
        """
        Fit the sampler by computing the centroid and distances.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data features.
        y : array-like of shape (n_samples,)
            Target values (class labels).
            
        Returns
        -------
        self : object
            Returns self.
        """
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.array(X)
        y_arr = y.values if isinstance(y, pd.Series) else np.array(y)
        
        unique, counts = np.unique(y_arr, return_counts=True)
        if len(unique) != 2:
            raise ValueError("This sampler only supports binary classification.")
        
        minority_idx = np.argmin(counts)
        majority_idx = np.argmax(counts)
        
        self.minority_label_ = unique[minority_idx]
        self.majority_label_ = unique[majority_idx]
        
        majority_mask = y_arr == self.majority_label_
        X_majority = X_arr[majority_mask]
        
        self.centroid_ = np.mean(X_majority, axis=0)
        
        distances = np.sqrt(np.sum((X_majority - self.centroid_) ** 2, axis=1))
        self.mean_distance_ = np.mean(distances)
        
        return self
    
    def _compute_distance_from_centroid(self, X: np.ndarray) -> np.ndarray:
        """
        Compute Euclidean distance from each sample to the centroid.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
            
        Returns
        -------
        distances : np.ndarray
            Array of distances.
        """
        return np.sqrt(np.sum((X - self.centroid_) ** 2, axis=1))
    
    def resample(self, X: Union[pd.DataFrame, np.ndarray], 
                 y: Union[pd.Series, np.ndarray]) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Perform under-sampling on the majority class.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target values.
            
        Returns
        -------
        X_resampled : pd.DataFrame
            Resampled feature matrix.
        y_resampled : pd.Series
            Resampled target values.
        """
        columns = X.columns.tolist() if isinstance(X, pd.DataFrame) else None
        index_name = X.index.name if isinstance(X, pd.DataFrame) else None
        
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.array(X)
        y_arr = y.values if isinstance(y, pd.Series) else np.array(y)
        
        majority_mask = y_arr == self.majority_label_
        minority_mask = y_arr == self.minority_label_
        
        X_majority = X_arr[majority_mask]
        X_minority = X_arr[minority_mask]
        
        y_majority = y_arr[majority_mask]
        y_minority = y_arr[minority_mask]
        
        majority_indices = np.where(majority_mask)[0]
        
        distances = self._compute_distance_from_centroid(X_majority)
        
        distance_from_mean = np.abs(distances - self.mean_distance_)
        
        sorted_indices = np.argsort(distance_from_mean)
        
        n_samples = len(X_minority)
        selected_indices = sorted_indices[:n_samples]
        
        X_majority_selected = X_majority[selected_indices]
        y_majority_selected = y_majority[selected_indices]
        
        X_resampled = np.vstack([X_majority_selected, X_minority])
        y_resampled = np.concatenate([y_majority_selected, y_minority])
        
        if columns is not None:
            X_resampled = pd.DataFrame(X_resampled, columns=columns)
        else:
            X_resampled = pd.DataFrame(X_resampled)
            
        y_resampled = pd.Series(y_resampled, name='class')
        
        return X_resampled, y_resampled
    
    def fit_resample(self, X: Union[pd.DataFrame, np.ndarray], 
                     y: Union[pd.Series, np.ndarray]) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit and resample in one step.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target values.
            
        Returns
        -------
        X_resampled : pd.DataFrame
            Resampled feature matrix.
        y_resampled : pd.Series
            Resampled target values.
        """
        self.fit(X, y)
        return self.resample(X, y)
    
    def get_sampling_stats(self) -> dict:
        """
        Get statistics about the sampling process.
        
        Returns
        -------
        stats : dict
            Dictionary containing sampling statistics.
        """
        return {
            'majority_label': self.majority_label_,
            'minority_label': self.minority_label_,
            'centroid': self.centroid_,
            'mean_distance': self.mean_distance_
        }


class RandomUnderSampler:
    """
    Random under-sampling for comparison purposes.
    
    This class implements simple random under-sampling where majority class
    samples are randomly selected to match the minority class count.
    
    Parameters
    ----------
    random_state : int, optional (default=42)
        Random state for reproducibility.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.majority_label_ = None
        self.minority_label_ = None
        
    def fit_resample(self, X: Union[pd.DataFrame, np.ndarray], 
                     y: Union[pd.Series, np.ndarray]) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit and resample using random under-sampling.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target values.
            
        Returns
        -------
        X_resampled : pd.DataFrame
            Resampled feature matrix.
        y_resampled : pd.Series
            Resampled target values.
        """
        np.random.seed(self.random_state)
        
        columns = X.columns.tolist() if isinstance(X, pd.DataFrame) else None
        
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.array(X)
        y_arr = y.values if isinstance(y, pd.Series) else np.array(y)
        
        unique, counts = np.unique(y_arr, return_counts=True)
        minority_idx = np.argmin(counts)
        majority_idx = np.argmax(counts)
        
        self.minority_label_ = unique[minority_idx]
        self.majority_label_ = unique[majority_idx]
        
        majority_mask = y_arr == self.majority_label_
        minority_mask = y_arr == self.minority_label_
        
        X_majority = X_arr[majority_mask]
        X_minority = X_arr[minority_mask]
        
        y_majority = y_arr[majority_mask]
        y_minority = y_arr[minority_mask]
        
        n_samples = len(X_minority)
        selected_indices = np.random.choice(len(X_majority), size=n_samples, replace=False)
        
        X_majority_selected = X_majority[selected_indices]
        y_majority_selected = y_majority[selected_indices]
        
        X_resampled = np.vstack([X_majority_selected, X_minority])
        y_resampled = np.concatenate([y_majority_selected, y_minority])
        
        if columns is not None:
            X_resampled = pd.DataFrame(X_resampled, columns=columns)
        else:
            X_resampled = pd.DataFrame(X_resampled)
            
        y_resampled = pd.Series(y_resampled, name='class')
        
        return X_resampled, y_resampled


def compute_imbalance_ratio(y: Union[pd.Series, np.ndarray]) -> float:
    """
    Compute the imbalance ratio of a dataset.
    
    Parameters
    ----------
    y : array-like
        Target values.
        
    Returns
    -------
    ir : float
        Imbalance ratio (majority count / minority count).
    """
    y_arr = y.values if isinstance(y, pd.Series) else np.array(y)
    unique, counts = np.unique(y_arr, return_counts=True)
    return max(counts) / min(counts)


def print_class_distribution(y: Union[pd.Series, np.ndarray], 
                            title: str = "Class Distribution") -> None:
    """
    Print the class distribution of a dataset.
    
    Parameters
    ----------
    y : array-like
        Target values.
    title : str
        Title for the output.
    """
    y_arr = y.values if isinstance(y, pd.Series) else np.array(y)
    unique, counts = np.unique(y_arr, return_counts=True)
    total = len(y_arr)
    
    print(f"\n{title}")
    print("-" * 40)
    for label, count in zip(unique, counts):
        percentage = (count / total) * 100
        print(f"  Class {label}: {count} samples ({percentage:.2f}%)")
    print(f"  Total: {total} samples")
    print(f"  Imbalance Ratio: {compute_imbalance_ratio(y):.2f}")
