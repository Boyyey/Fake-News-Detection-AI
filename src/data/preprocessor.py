"""
Text preprocessing utilities for the Fake News Detection system.
Handles cleaning, normalization, and preparation of text data for modeling.
"""
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from bs4 import BeautifulSoup
from typing import List, Callable, Optional, Union
import pandas as pd
import logging

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextPreprocessor:
    """A class for preprocessing text data for fake news detection."""
    
    def __init__(self, 
                 remove_stopwords: bool = True,
                 lemmatize: bool = True,
                 lowercase: bool = True,
                 remove_punctuation: bool = True,
                 custom_stopwords: Optional[List[str]] = None):
        """Initialize the text preprocessor.
        
        Args:
            remove_stopwords: Whether to remove stopwords
            lemmatize: Whether to lemmatize words
            lowercase: Whether to convert text to lowercase
            remove_punctuation: Whether to remove punctuation
            custom_stopwords: Additional stopwords to remove
        """
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        
        # Initialize NLTK components
        self.stop_words = set(stopwords.words('english'))
        if custom_stopwords:
            self.stop_words.update(custom_stopwords)
        
        self.lemmatizer = WordNetLemmatizer()
        self.punctuation = string.punctuation + '\n\r\t' + '“”‘’–—'
        
        # Compile regex patterns for better performance
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.html_pattern = re.compile(r'<.*?>|&([a-z0-9]+|#[0-9]{1,6}|#x[0-9a-f]{1,6});')
        self.mention_hashtag_pattern = re.compile(r'(@|#)\w+')
        self.non_alpha_pattern = re.compile(r'[^a-zA-Z\s]')
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess a single text document.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        
        # Convert to string in case input is not string
        text = str(text)
        
        # Remove HTML tags
        text = self.html_pattern.sub('', text)
        
        # Remove URLs
        text = self.url_pattern.sub('', text)
        
        # Remove mentions and hashtags
        text = self.mention_hashtag_pattern.sub('', text)
        
        # Remove extra whitespace and newlines
        text = ' '.join(text.split())
        
        # Convert to lowercase if specified
        if self.lowercase:
            text = text.lower()
        
        # Tokenize the text
        tokens = word_tokenize(text)
        
        # Remove punctuation if specified
        if self.remove_punctuation:
            tokens = [token for token in tokens if token not in self.punctuation]
        
        # Remove stopwords if specified
        if self.remove_stopwords:
            tokens = [token for token in tokens if token.lower() not in self.stop_words]
        
        # Lemmatize if specified
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Join tokens back into a single string
        return ' '.join(tokens)
    
    def process_dataframe(self, 
                         df: pd.DataFrame, 
                         text_column: str = 'text', 
                         inplace: bool = False) -> pd.DataFrame:
        """Process a pandas DataFrame containing text data.
        
        Args:
            df: Input DataFrame
            text_column: Name of the column containing text data
            inplace: Whether to modify the DataFrame in place
            
        Returns:
            Processed DataFrame with cleaned text
        """
        if not inplace:
            df = df.copy()
        
        # Create a new column for cleaned text
        cleaned_col = f"{text_column}_cleaned"
        df[cleaned_col] = df[text_column].apply(self.clean_text)
        
        return df
    
    def process_batch(self, texts: List[str]) -> List[str]:
        """Process a list of text documents in batch.
        
        Args:
            texts: List of text documents to process
            
        Returns:
            List of processed text documents
        """
        return [self.clean_text(text) for text in texts]
    
    def process_news_article(self, article: Union[str, dict]) -> str:
        """Process a news article, which can be a string or a dictionary with article fields.
        
        Args:
            article: Either a string (article text) or a dictionary containing article fields
            
        Returns:
            Processed article text
        """
        if isinstance(article, dict):
            # Combine title and text if available
            text_parts = []
            if 'title' in article:
                text_parts.append(article['title'])
            if 'text' in article:
                text_parts.append(article['text'])
            text = ' '.join(text_parts)
        else:
            text = article
            
        return self.clean_text(text)

def get_default_preprocessor() -> TextPreprocessor:
    """Get a preconfigured text preprocessor with default settings."""
    # Common words that might not be useful for fake news detection
    custom_stopwords = [
        'said', 'say', 'says', 'also', 'would', 'could', 'one', 'two', 'three',
        'first', 'last', 'new', 'like', 'us', 'get', 'go', 'make', 'take', 'use'
    ]
    
    return TextPreprocessor(
        remove_stopwords=True,
        lemmatize=True,
        lowercase=True,
        remove_punctuation=True,
        custom_stopwords=custom_stopwords
    )
