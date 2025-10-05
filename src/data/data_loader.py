"""
Data loading utilities for the Fake News Detection system.
Supports loading from various sources including CSV, JSON, and web APIs.
"""
import os
import json
import pandas as pd
from typing import Union, Dict, List, Optional
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """A class to handle loading of fake news datasets from various sources."""
    
    def __init__(self, data_dir: str = "../data/raw"):
        """Initialize the DataLoader with a data directory.
        
        Args:
            data_dir: Path to the directory containing raw data files
        """
        self.data_dir = Path(data_dir)
        self.supported_formats = ['.csv', '.json', '.parquet', '.xlsx']
    
    def load_dataset(self, file_path: str, **kwargs) -> pd.DataFrame:
        """Load a dataset from a file.
        
        Args:
            file_path: Path to the data file
            **kwargs: Additional arguments to pass to the pandas read function
            
        Returns:
            pd.DataFrame: Loaded data as a pandas DataFrame
            
        Raises:
            ValueError: If the file format is not supported
            FileNotFoundError: If the file does not exist
        """
        file_path = Path(file_path)
        if not file_path.exists():
            # Try relative to data directory if absolute path not found
            file_path = self.data_dir / file_path
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
        
        suffix = file_path.suffix.lower()
        
        if suffix == '.csv':
            return pd.read_csv(file_path, **kwargs)
        elif suffix == '.json':
            return pd.read_json(file_path, **kwargs)
        elif suffix == '.parquet':
            return pd.read_parquet(file_path, **kwargs)
        elif suffix == '.xlsx':
            return pd.read_excel(file_path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Supported formats: {', '.join(self.supported_formats)}")
    
    def load_liar_dataset(self) -> Dict[str, pd.DataFrame]:
        """Load the LIAR dataset.
        
        Returns:
            Dict containing train, validation, and test DataFrames
        """
        datasets = {}
        for split in ['train', 'valid', 'test']:
            try:
                file_path = self.data_dir / 'liar' / f'{split}.tsv'
                df = pd.read_csv(
                    file_path,
                    sep='\t',
                    header=None,
                    names=['id', 'label', 'statement', 'subject', 'speaker', 'job', 'state', 'party',
                          'barely_true', 'false', 'half_true', 'mostly_true', 'pants_on_fire',
                          'context']
                )
                datasets[split] = df
            except Exception as e:
                logger.warning(f"Could not load LIAR {split} set: {e}")
        
        return datasets
    
    def load_fakenewsnet_dataset(self, dataset_type: str = 'gossipcop') -> Dict[str, pd.DataFrame]:
        """Load the FakeNewsNet dataset.
        
        Args:
            dataset_type: Type of dataset ('gossipcop' or 'politifact')
            
        Returns:
            Dict containing the loaded dataset
        """
        dataset_path = self.data_dir / 'fakenewsnet' / dataset_type
        if not dataset_path.exists():
            raise FileNotFoundError(f"FakeNewsNet dataset not found at {dataset_path}")
        
        data = []
        for label in ['fake', 'real']:
            label_path = dataset_path / label
            if not label_path.exists():
                continue
                
            for news_file in label_path.glob('**/news content.json'):
                with open(news_file, 'r', encoding='utf-8') as f:
                    try:
                        news_data = json.load(f)
                        news_data['label'] = 0 if label == 'fake' else 1
                        data.append(news_data)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Error loading {news_file}: {e}")
        
        return pd.DataFrame(data)

def load_example_data() -> Dict[str, pd.DataFrame]:
    """Load example data for quick testing and development.
    
    Returns:
        Dict containing example train and test DataFrames
    """
    train_data = {
        'text': [
            'This is a true news article about important events.',
            'Completely fabricated story with no basis in reality.',
            'This claim has been verified by multiple sources.',
            'Misleading headline that exaggerates the facts.'
        ],
        'label': [1, 0, 1, 0],
        'source': ['reliable.com', 'fake-news.org', 'trusted-news.com', 'clickbait.net']
    }
    
    test_data = {
        'text': [
            'Another verified piece of information.',
            'This is completely made up and false.'
        ],
        'label': [1, 0],
        'source': ['reliable.com', 'fake-news.org']
    }
    
    return {
        'train': pd.DataFrame(train_data),
        'test': pd.DataFrame(test_data)
    }
