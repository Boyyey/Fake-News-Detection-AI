"""
Base model class and utilities for fake news detection.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseModel(ABC, nn.Module):
    """Abstract base class for all fake news detection models."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the base model.
        
        Args:
            config: Configuration dictionary containing model hyperparameters
        """
        super().__init__()
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        """Forward pass of the model."""
        pass
    
    @abstractmethod
    def predict_proba(self, texts: list) -> np.ndarray:
        """Predict class probabilities for input texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            Array of predicted probabilities for each class
        """
        pass
    
    @abstractmethod
    def train_epoch(self, 
                   train_loader: DataLoader, 
                   criterion: nn.Module,
                   device: torch.device) -> Tuple[float, float]:
        """Train the model for one epoch.
        
        Args:
            train_loader: DataLoader for training data
            criterion: Loss function
            device: Device to train on (CPU/GPU)
            
        Returns:
            Tuple of (average_loss, accuracy) for the epoch
        """
        pass
    
    @abstractmethod
    def evaluate(self, 
                data_loader: DataLoader, 
                criterion: nn.Module,
                device: torch.device) -> Dict[str, float]:
        """Evaluate the model on a dataset.
        
        Args:
            data_loader: DataLoader for evaluation data
            criterion: Loss function
            device: Device to evaluate on (CPU/GPU)
            
        Returns:
            Dictionary of evaluation metrics
        """
        pass
    
    def save(self, output_dir: str):
        """Save the model and configuration.
        
        Args:
            output_dir: Directory to save the model
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model state dict
        model_path = os.path.join(output_dir, "pytorch_model.bin")
        torch.save(self.state_dict(), model_path)
        
        # Save configuration
        config_path = os.path.join(output_dir, "config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2)
        
        logger.info(f"Model saved to {output_dir}")
    
    @classmethod
    def load(cls, model_dir: str, **kwargs):
        """Load a model from disk.
        
        Args:
            model_dir: Directory containing the saved model
            **kwargs: Additional arguments to pass to the model constructor
            
        Returns:
            Loaded model instance
        """
        config_path = os.path.join(model_dir, "config.json")
        model_path = os.path.join(model_dir, "pytorch_model.bin")
        
        # Load configuration
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # Update config with any new parameters
        config.update(kwargs)
        
        # Create model instance
        model = cls(config)
        
        # Load weights
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        
        return model
    
    def get_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities for each class
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Precision, recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary' if len(set(y_true)) == 2 else 'weighted', zero_division=0
        )
        metrics.update({
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
        
        # ROC-AUC (only for binary classification with probability estimates)
        if len(y_prob.shape) == 1 or y_prob.shape[1] == 2:
            if len(set(y_true)) > 1:  # At least two classes needed for AUC
                try:
                    if y_prob.shape[1] == 2:
                        y_prob_roc = y_prob[:, 1]  # Use positive class probability
                    else:
                        y_prob_roc = y_prob
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob_roc)
                except Exception as e:
                    logger.warning(f"Could not calculate ROC-AUC: {e}")
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, output_path: Optional[str] = None):
        """Plot and optionally save a confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            output_path: Path to save the plot (if None, plot is shown)
        """
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Fake', 'Real'], 
                   yticklabels=['Fake', 'Real'])
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        
        if output_path:
            plt.savefig(output_path, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def print_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray):
        """Print a classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        """
        report = classification_report(
            y_true, y_pred, 
            target_names=['Fake', 'Real'],
            digits=4
        )
        print("\nClassification Report:")
        print(report)
