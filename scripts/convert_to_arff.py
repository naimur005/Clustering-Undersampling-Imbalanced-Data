#!/usr/bin/env python3
"""
CSV to ARFF Converter

This script converts CSV files to ARFF format for use with Weka.

Usage:
    python convert_to_arff.py --input data.csv --output data.arff
    python convert_to_arff.py --input-dir processed/ --output-dir weka/
    
Author: Abdul Hady Akash, Md. Naimur Rahman, et al.
Published: IEEE CCET 2022
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import csv_to_arff, batch_convert_to_arff


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Convert CSV files to ARFF format for Weka',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python convert_to_arff.py --input Under_sampled.csv --output Under_sampled.arff
  python convert_to_arff.py --input-dir processed/ --output-dir weka/
        """
    )
    
    parser.add_argument(
        '--input', type=str, default=None,
        help='Path to input CSV file'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Path to output ARFF file'
    )
    parser.add_argument(
        '--input-dir', type=str, default=None,
        help='Directory containing CSV files (for batch conversion)'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Directory for output ARFF files (for batch conversion)'
    )
    parser.add_argument(
        '--relation', type=str, default='dataset',
        help='Relation name for ARFF file (default: dataset)'
    )
    parser.add_argument(
        '--class-col', type=str, default='class',
        help='Name of the class column (default: class)'
    )
    
    args = parser.parse_args()
    
    if args.input and args.output:
        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            sys.exit(1)
        
        print(f"Converting: {args.input} -> {args.output}")
        csv_to_arff(args.input, args.output, args.relation, args.class_col)
        print("Conversion complete!")
    
    elif args.input_dir and args.output_dir:
        if not os.path.exists(args.input_dir):
            print(f"Error: Input directory not found: {args.input_dir}")
            sys.exit(1)
        
        print(f"Batch converting files from: {args.input_dir}")
        print(f"Output directory: {args.output_dir}")
        batch_convert_to_arff(args.input_dir, args.output_dir, args.relation)
        print("Batch conversion complete!")
    
    else:
        parser.error("Either --input/--output or --input-dir/--output-dir must be specified")


if __name__ == '__main__':
    main()
