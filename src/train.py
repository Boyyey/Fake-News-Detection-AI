"""
Training script for the Fake News Detection model.
"""
import os
import json
import argparse
import logging
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from transformers import get_linear_schedule_with_warmup
import numpy as np
import pandas as pd

from models.bert_model import BERTFakeNewsDetector
from data.dataset import FakeNewsDataset, MultiModalDataset
from data.data_loader import DataLoader as DataLoaderUtil
from data.preprocessor import TextPreprocessor
from data.feature_engineering import FeatureExtractor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Trainer:
    """Trainer class for the fake news detection model."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the trainer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Set random seed
        set_seed(config.get('seed', 42))
        
        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        
        # Data loaders
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        # Output directory
        self.output_dir = config.get('output_dir', 'outputs')
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Save config
        self._save_config()
    
    def _save_config(self):
        """Save the configuration to a file."""
        config_path = os.path.join(self.output_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    def prepare_data(self):
        """Prepare the data loaders."""
        logger.info("Preparing data...")
        
        # Initialize data loader
        data_loader = DataLoaderUtil()
        
        # Load dataset
        dataset_name = self.config.get('dataset', 'liar')
        if dataset_name == 'liar':
            datasets = data_loader.load_liar_dataset()
            
            # Combine train and validation sets if needed
            if 'train' in datasets and 'valid' in datasets:
                train_df = pd.concat([datasets['train'], datasets['valid']])
            else:
                train_df = datasets.get('train')
            
            test_df = datasets.get('test')
            
            # Map labels to binary (0: fake, 1: real)
            # LIAR dataset labels: 'false', 'mostly-false', 'half-true', 'mostly-true', 'true', 'pants-fire'
            # We'll consider 'false' and 'pants-fire' as fake (0), others as real (1)
            fake_labels = ['false', 'pants-fire']
            
            if train_df is not None:
                train_df['label'] = train_df['label'].apply(
                    lambda x: 0 if x.lower() in fake_labels else 1
                )
            
            if test_df is not None:
                test_df['label'] = test_df['label'].apply(
                    lambda x: 0 if x.lower() in fake_labels else 1
                )
        else:
            # Load example data for testing
            logger.warning(f"Dataset {dataset_name} not found. Using example data.")
            datasets = data_loader.load_example_data()
            train_df = datasets['train']
            test_df = datasets['test']
        
        # Initialize tokenizer and preprocessor
        self.model = BERTFakeNewsDetector(self.config)
        tokenizer = self.model.tokenizer
        
        # Preprocess text
        preprocessor = TextPreprocessor()
        
        if train_df is not None:
            train_df['text_cleaned'] = train_df['statement'].apply(preprocessor.clean_text)
            train_texts = train_df['text_cleaned'].tolist()
            train_labels = train_df['label'].tolist()
        else:
            train_texts, train_labels = [], []
        
        if test_df is not None:
            test_df['text_cleaned'] = test_df['statement'].apply(preprocessor.clean_text)
            test_texts = test_df['text_cleaned'].tolist()
            test_labels = test_df['label'].tolist()
        else:
            test_texts, test_labels = [], []
        
        # Create datasets
        self.train_dataset = FakeNewsDataset(
            texts=train_texts,
            labels=train_labels,
            tokenizer=tokenizer,
            max_length=self.config.get('max_length', 128)
        )
        
        self.test_dataset = FakeNewsDataset(
            texts=test_texts,
            labels=test_labels,
            tokenizer=tokenizer,
            max_length=self.config.get('max_length', 128)
        )
        
        # Split into train and validation sets
        val_size = int(0.1 * len(self.train_dataset))
        train_size = len(self.train_dataset) - val_size
        self.train_dataset, self.val_dataset = random_split(
            self.train_dataset, [train_size, val_size]
        )
        
        # Create data loaders
        batch_size = self.config.get('batch_size', 16)
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        logger.info(f"Train samples: {len(self.train_dataset)}")
        logger.info(f"Validation samples: {len(self.val_dataset)}")
        logger.info(f"Test samples: {len(self.test_dataset)}")
    
    def setup_model(self):
        """Initialize the model, optimizer, and loss function."""
        logger.info("Setting up model...")
        
        # Initialize model
        self.model = BERTFakeNewsDetector(self.config).to(self.device)
        
        # Set up optimizer and scheduler
        num_epochs = self.config.get('num_epochs', 3)
        learning_rate = self.config.get('learning_rate', 2e-5)
        weight_decay = self.config.get('weight_decay', 0.01)
        
        # Calculate total training steps
        total_steps = len(self.train_loader) * num_epochs
        warmup_steps = int(total_steps * 0.1)  # 10% of training steps for warmup
        
        # Configure optimizer and scheduler
        self.model.configure_optimizers(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            num_training_steps=total_steps,
            num_warmup_steps=warmup_steps
        )
        
        # Loss function
        self.criterion = CrossEntropyLoss()
        
        logger.info(f"Model initialized on {self.device}")
    
    def train(self):
        """Train the model."""
        if self.model is None or self.train_loader is None:
            raise ValueError("Model and data loaders must be initialized before training.")
        
        logger.info("Starting training...")
        
        best_val_loss = float('inf')
        patience = self.config.get('patience', 3)
        patience_counter = 0
        num_epochs = self.config.get('num_epochs', 3)
        
        # Training loop
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            
            # Train for one epoch
            train_loss, train_acc = self.model.train_epoch(
                self.train_loader,
                self.criterion,
                self.device
            )
            
            # Evaluate on validation set
            val_metrics = self.model.evaluate(
                self.val_loader,
                self.criterion,
                self.device
            )
            
            # Log metrics
            logger.info(f"Epoch {epoch + 1} - "
                       f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                       f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}, "
                       f"Val F1: {val_metrics['f1']:.4f}")
            
            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                self._save_model('best_model')
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping after {patience} epochs without improvement.")
                    break
        
        # Load best model
        self._load_model('best_model')
    
    def evaluate(self):
        """Evaluate the model on the test set."""
        if self.model is None or self.test_loader is None:
            raise ValueError("Model and test data loader must be initialized before evaluation.")
        
        logger.info("Evaluating on test set...")
        
        # Evaluate on test set
        test_metrics = self.model.evaluate(
            self.test_loader,
            self.criterion,
            self.device
        )
        
        # Log metrics
        logger.info("\nTest Results:")
        for metric, value in test_metrics.items():
            logger.info(f"{metric}: {value:.4f}")
        
        # Save test results
        with open(os.path.join(self.output_dir, 'test_results.json'), 'w') as f:
            json.dump(test_metrics, f, indent=2)
        
        return test_metrics
    
    def _save_model(self, name: str):
        """Save the model.
        
        Args:
            name: Name to save the model as
        """
        save_dir = os.path.join(self.output_dir, name)
        os.makedirs(save_dir, exist_ok=True)
        self.model.save(save_dir)
    
    def _load_model(self, name: str):
        """Load a saved model.
        
        Args:
            name: Name of the saved model
        """
        model_dir = os.path.join(self.output_dir, name)
        self.model = BERTFakeNewsDetector.load(model_dir)
        self.model.to(self.device)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train a fake news detection model.')
    
    # Data arguments
    parser.add_argument('--dataset', type=str, default='liar',
                       help='Name of the dataset to use')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Directory containing the dataset')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default='bert-base-uncased',
                       help='Name of the pre-trained model to use')
    parser.add_argument('--max_length', type=int, default=128,
                       help='Maximum sequence length')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--patience', type=int, default=3,
                       help='Number of epochs to wait before early stopping')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Directory to save model outputs')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()

def main():
    """Main function for training the model."""
    # Parse command line arguments
    args = parse_args()
    
    # Create output directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Create configuration dictionary
    config = {
        'dataset': args.dataset,
        'data_dir': args.data_dir,
        'model_name': args.model_name,
        'max_length': args.max_length,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'patience': args.patience,
        'output_dir': output_dir,
        'seed': args.seed
    }
    
    # Set random seed
    set_seed(config['seed'])
    
    # Initialize trainer
    trainer = Trainer(config)
    
    # Prepare data
    trainer.prepare_data()
    
    # Setup model
    trainer.setup_model()
    
    # Train the model
    trainer.train()
    
    # Evaluate on test set
    test_metrics = trainer.evaluate()
    
    # Save the final model
    trainer._save_model('final_model')
    
    logger.info(f"Training complete. Model and results saved to {output_dir}")

if __name__ == '__main__':
    main()
