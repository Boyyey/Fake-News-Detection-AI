"""
BERT-based model for fake news detection.
"""
import os
import json
import logging
from typing import Dict, Any, List, Tuple, Optional, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertModel, BertTokenizer, BertConfig,
    AdamW, get_linear_schedule_with_warmup
)
from tqdm import tqdm

from .base_model import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BERTFakeNewsDetector(BaseModel):
    """BERT-based model for fake news detection."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the BERT model.
        
        Args:
            config: Configuration dictionary containing model hyperparameters
        """
        super().__init__(config)
        
        # Model configuration
        self.model_name = config.get('model_name', 'bert-base-uncased')
        self.num_labels = config.get('num_labels', 2)
        self.max_length = config.get('max_length', 128)
        self.dropout = config.get('dropout', 0.1)
        
        # Initialize BERT model
        self.bert = BertModel.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            output_attentions=False,
            output_hidden_states=False
        )
        
        # Classifier head
        self.dropout = nn.Dropout(self.dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, self.num_labels)
        
        # Initialize tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        
        # Move to device
        self.to(self.device)
        
        logger.info(f"Initialized BERT model with {self.num_labels} classes")
    
    def forward(self, input_ids: torch.Tensor, 
               attention_mask: Optional[torch.Tensor] = None,
               token_type_ids: Optional[torch.Tensor] = None,
               labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass of the model.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            token_type_ids: Token type IDs (for sentence pairs)
            labels: Ground truth labels
            
        Returns:
            Dictionary containing model outputs
        """
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Get the [CLS] token representation
        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        outputs = {"logits": logits, "hidden_states": pooled_output}
        
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            outputs["loss"] = loss
        
        return outputs
    
    def tokenize(self, texts: List[str], max_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """Tokenize input texts.
        
        Args:
            texts: List of input texts
            max_length: Maximum sequence length
            
        Returns:
            Dictionary containing tokenized inputs
        """
        if max_length is None:
            max_length = self.max_length
            
        return self.tokenizer(
            texts,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_attention_mask=True,
            return_token_type_ids=True
        )
    
    def predict_proba(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Predict class probabilities for input texts.
        
        Args:
            texts: List of input texts
            batch_size: Batch size for inference
            
        Returns:
            Array of predicted probabilities for each class
        """
        self.eval()
        all_probs = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenize(batch_texts)
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            token_type_ids = inputs.get('token_type_ids', None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
                logits = outputs['logits']
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs.cpu().numpy())
        
        # Concatenate all batch results
        all_probs = np.concatenate(all_probs, axis=0)
        return all_probs
    
    def predict(self, texts: List[str], batch_size: int = 32, threshold: float = 0.5) -> np.ndarray:
        """Predict class labels for input texts.
        
        Args:
            texts: List of input texts
            batch_size: Batch size for inference
            threshold: Decision threshold for binary classification
            
        Returns:
            Array of predicted class labels
        """
        probs = self.predict_proba(texts, batch_size)
        
        if self.num_labels == 2:  # Binary classification
            return (probs[:, 1] >= threshold).astype(int)
        else:  # Multi-class classification
            return np.argmax(probs, axis=1)
    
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
        self.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            token_type_ids = batch.get('token_type_ids', None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels
            )
            
            loss = outputs["loss"]
            logits = outputs["logits"]
            
            # Backward pass and optimize
            loss.backward()
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            
            # Update parameters
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Calculate metrics
            _, predicted = torch.max(logits, 1)
            correct = (predicted == labels).sum().item()
            
            # Update running totals
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += correct
            total_samples += batch_size
            
            # Update progress bar
            avg_loss = total_loss / total_samples
            accuracy = total_correct / total_samples
            progress_bar.set_postfix({
                'loss': f"{avg_loss:.4f}",
                'acc': f"{accuracy:.4f}"
            })
        
        # Calculate epoch metrics
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        return avg_loss, accuracy
    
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
        self.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        all_labels = []
        all_predictions = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                # Move batch to device
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                token_type_ids = batch.get('token_type_ids', None)
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(device)
                
                # Forward pass
                outputs = self(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels
                )
                
                loss = outputs["loss"]
                logits = outputs["logits"]
                
                # Calculate metrics
                _, predicted = torch.max(logits, 1)
                probs = torch.softmax(logits, dim=-1)
                
                # Update running totals
                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (predicted == labels).sum().item()
                total_samples += batch_size
                
                # Store predictions and labels
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        # Additional metrics
        all_labels = np.array(all_labels)
        all_predictions = np.array(all_predictions)
        all_probs = np.array(all_probs)
        
        metrics = self.get_metrics(all_labels, all_predictions, all_probs)
        metrics.update({
            'loss': avg_loss,
            'accuracy': accuracy
        })
        
        return metrics
    
    def configure_optimizers(self, 
                           learning_rate: float = 2e-5,
                           weight_decay: float = 0.01,
                           num_training_steps: Optional[int] = None,
                           num_warmup_steps: Optional[int] = None):
        """Configure the optimizer and learning rate scheduler.
        
        Args:
            learning_rate: Learning rate
            weight_decay: Weight decay for L2 regularization
            num_training_steps: Total number of training steps
            num_warmup_steps: Number of warmup steps for learning rate scheduling
        """
        # Prepare optimizer and schedule (linear warmup and decay)
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in self.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        self.optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)
        
        if num_training_steps is not None and num_warmup_steps is not None:
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        else:
            self.scheduler = None
