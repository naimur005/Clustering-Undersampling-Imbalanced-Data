# Clustering-Undersampling-Imbalanced-Data
Clustering-Based Under-Sampling with Normalization in Class-Imbalanced Data

A machine learning project implementing clustering-based under-sampling techniques to handle class imbalance in datasets. This approach uses distance-based selection from cluster centroids to select representative samples from the majority class, combined with normalization for improved classification performance.


> **Paper:** "Clustering-Based Under-Sampling with Normalization in Class-Imbalanced Data" - IEEE CCET 2022

## Overview

Class imbalance occurs when one class has significantly fewer samples than another. This project implements a **clustering-based under-sampling** strategy that selects representative samples from the majority class based on distance to the class centroid.

**Key Idea:**
1. Compute centroid of majority class
2. Calculate distance of each sample to centroid
3. Select samples closest to the mean distance (most representative)
4. Combine with minority class to create balanced dataset


## Usage

### Run Classification (Python)
```bash
# All datasets
python scripts/run_classification.py --all

# Single dataset
python scripts/run_classification.py --dataset yeast3
```

### Run Preprocessing Only
```bash
python scripts/run_experiment.py --dataset yeast3
```

## 📊 Datasets

10 benchmark datasets from [KEEL Repository](https://sci2s.ugr.es/keel/datasets.php):

| Dataset | Samples | Features | Imbalance Ratio |
|---------|---------|----------|-----------------|
| abalone19 | 4174 | 8 | 129.44 |
| iris0 | 150 | 4 | 2.00 |
| page-blocks0 | 5472 | 10 | 8.79 |
| segment0 | 2308 | 19 | 6.02 |
| vehicle1 | 846 | 18 | 2.90 |
| vowel0 | 988 | 13 | 9.88 |
| yeast1 | 1484 | 8 | 2.46 |
| yeast3 | 1484 | 8 | 8.10 |
| yeast5 | 1484 | 8 | 32.73 |
| yeast6 | 1484 | 8 | 41.40 |

### Algorithm

```
Algorithm: Clustering-Based Under-Sampling (CUS)

Input: Imbalanced dataset D with features X and labels y
Output: Balanced dataset D'

1. Split D into majority class (M) and minority class (m)
2. Calculate centroid C of majority class M:
   C = mean(M, axis=0)
3. For each sample xi in M:
   di = euclidean_distance(xi, C)
4. Calculate mean distance: μ = mean(d)
5. For each sample xi in M:
   δi = |di - μ|
6. Sort M by δ in ascending order
7. Select top |m| samples from sorted M as M'
8. D' = M' ∪ m
9. Return D'
```

## 📚 Citation

```bibtex
@inproceedings{akash2022clustering,
  title={Clustering-Based Under-Sampling with Normalization in Class-Imbalanced Data},
  author={Akash, Abdul Hady and Mahi, Fabiha Faiz and Mondal, Tanmoy and 
          Rahman, Md. Naimur and Ishrak, Ibne Farhan and Rahman, Mohammad Azizur and 
          Arnob, Shad and Alvee, Sajan Mahamud},
  booktitle={IEEE International Conference on Current Development in Engineering and Technology (CCET)},
  year={2022},
  organization={IEEE}
}
```

