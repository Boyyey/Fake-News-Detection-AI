"""
Dataset classes for fake news detection.
"""
from typing import Dict, List, Optional, Union
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class FakeNewsDataset(Dataset):
    """PyTorch Dataset for fake news detection."""
    
    def __init__(self, 
                 texts: List[str], 
                 labels: Optional[List[int]] = None,
                 tokenizer=None,
                 max_length: int = 128,
                 label_map: Optional[Dict[str, int]] = None):
        """Initialize the dataset.
        
        Args:
            texts: List of text samples
            labels: Optional list of labels (if None, will be used for inference)
            tokenizer: Tokenizer to use for text processing
            max_length: Maximum sequence length
            label_map: Mapping from label names to indices
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_map = label_map or {'fake': 0, 'real': 1}
        
        # If labels are strings, convert them to indices
        if self.labels is not None and isinstance(self.labels[0], str):
            self.labels = [self.label_map.get(label.lower(), 0) for label in self.labels]
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single item from the dataset.
        
        Args:
            idx: Index of the item to retrieve
            
        Returns:
            Dictionary containing the tokenized text and label (if available)
        """
        text = str(self.texts[idx])
        
        # Tokenize the text
        if self.tokenizer is not None:
            inputs = self.tokenizer(
                text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
                return_attention_mask=True,
                return_token_type_ids=True
            )
            
            # Convert to format expected by the model
            item = {
                'input_ids': inputs['input_ids'].squeeze(0),
                'attention_mask': inputs['attention_mask'].squeeze(0)
            }
            
            # Add token type ids if available
            if 'token_type_ids' in inputs:
                item['token_type_ids'] = inputs['token_type_ids'].squeeze(0)
        else:
            # If no tokenizer, just return the raw text
            item = {'text': text}
        
        # Add label if available
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return item
    
    @classmethod
    def from_dataframe(cls, 
                      df: pd.DataFrame, 
                      text_column: str = 'text',
                      label_column: Optional[str] = None,
                      **kwargs):
        """Create a dataset from a pandas DataFrame.
        
        Args:
            df: Input DataFrame
            text_column: Name of the column containing text data
            label_column: Name of the column containing labels (optional)
            **kwargs: Additional arguments to pass to the constructor
            
        Returns:
            FakeNewsDataset instance
        """
        texts = df[text_column].tolist()
        labels = df[label_column].tolist() if label_column else None
        
        return cls(texts=texts, labels=labels, **kwargs)
    
    @classmethod
    def from_csv(cls, 
                file_path: str, 
                text_column: str = 'text',
                label_column: Optional[str] = None,
                **kwargs):
        """Create a dataset from a CSV file.
        
        Args:
            file_path: Path to the CSV file
            text_column: Name of the column containing text data
            label_column: Name of the column containing labels (optional)
            **kwargs: Additional arguments to pass to the constructor
            
        Returns:
            FakeNewsDataset instance
        """
        df = pd.read_csv(file_path)
        return cls.from_dataframe(df, text_column, label_column, **kwargs)


class MultiModalDataset(Dataset):
    """Dataset for multimodal fake news detection (text + metadata)."""
    
    def __init__(self, 
                 texts: List[str],
                 labels: Optional[List[int]] = None,
                 metadata: Optional[Dict[str, List]] = None,
                 tokenizer=None,
                 max_length: int = 128,
                 label_map: Optional[Dict[str, int]] = None):
        """Initialize the multimodal dataset.
        
        Args:
            texts: List of text samples
            labels: Optional list of labels (if None, will be used for inference)
            metadata: Dictionary of metadata features
            tokenizer: Tokenizer to use for text processing
            max_length: Maximum sequence length
            label_map: Mapping from label names to indices
        """
        self.texts = texts
        self.labels = labels
        self.metadata = metadata or {}
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_map = label_map or {'fake': 0, 'real': 1}
        
        # If labels are strings, convert them to indices
        if self.labels is not None and isinstance(self.labels[0], str):
            self.labels = [self.label_map.get(label.lower(), 0) for label in self.labels]
        
        # Convert metadata to numpy arrays
        self.metadata_arrays = {
            key: torch.tensor(np.array(values), dtype=torch.float32) 
            for key, values in self.metadata.items()
        }
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single item from the dataset."""
        text = str(self.texts[idx])
        
        # Tokenize the text
        if self.tokenizer is not None:
            inputs = self.tokenizer(
                text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
                return_attention_mask=True,
                return_token_type_ids=True
            )
            
            # Convert to format expected by the model
            item = {
                'input_ids': inputs['input_ids'].squeeze(0),
                'attention_mask': inputs['attention_mask'].squeeze(0)
            }
            
            # Add token type ids if available
            if 'token_type_ids' in inputs:
                item['token_type_ids'] = inputs['token_type_ids'].squeeze(0)
        else:
            # If no tokenizer, just return the raw text
            item = {'text': text}
        
        # Add metadata features
        for key, values in self.metadata_arrays.items():
            item[key] = values[idx]
        
        # Add label if available
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return item
    
    @classmethod
    def from_dataframe(cls, 
                      df: pd.DataFrame, 
                      text_column: str = 'text',
                      label_column: Optional[str] = None,
                      metadata_columns: Optional[List[str]] = None,
                      **kwargs):
        """Create a dataset from a pandas DataFrame.
        
        Args:
            df: Input DataFrame
            text_column: Name of the column containing text data
            label_column: Name of the column containing labels (optional)
            metadata_columns: List of column names to include as metadata
            **kwargs: Additional arguments to pass to the constructor
            
        Returns:
            MultiModalDataset instance
        """
        texts = df[text_column].tolist()
        labels = df[label_column].tolist() if label_column else None
        
        # Extract metadata
        metadata = {}
        if metadata_columns:
            for col in metadata_columns:
                if col in df.columns:
                    metadata[col] = df[col].values
        
        return cls(
            texts=texts, 
            labels=labels, 
            metadata=metadata, 
            **kwargs
        )
