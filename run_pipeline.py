"""Regenerate the cleaned dataset, model evaluation, graphs, and animations."""
from analysis.pipeline import run_pipeline

if __name__ == '__main__':
    result = run_pipeline()
    print('Pipeline completed.')
    print(f"Filtered rows: {result['filter']['rows_after']}")
    print(f"Test records: {result['model']['test_records']}")
    print(f"ECE: {result['metrics']['ece']:.4f}")
    print(f"MCE: {result['metrics']['mce']:.4f}")
    print(f"Brier score: {result['metrics']['brier']:.4f}")
