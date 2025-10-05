"""
Feature engineering for the Fake News Detection system.
Extracts various linguistic and statistical features from text data.
"""
import re
import string
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Union, Optional
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

# Download required NLTK data
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

class FeatureExtractor:
    """A class for extracting features from text data for fake news detection."""
    
    def __init__(self, 
                 use_linguistic: bool = True,
                 use_sentiment: bool = True,
                 use_readability: bool = True,
                 use_liwc: bool = False,
                 use_tfidf: bool = True,
                 max_tfidf_features: int = 1000,
                 n_components: int = 50):
        """Initialize the feature extractor.
        
        Args:
            use_linguistic: Whether to include linguistic features
            use_sentiment: Whether to include sentiment features
            use_readability: Whether to include readability features
            use_liwc: Whether to include LIWC-style features (requires LIWC dictionary)
            use_tfidf: Whether to include TF-IDF features
            max_tfidf_features: Maximum number of TF-IDF features to keep
            n_components: Number of components for dimensionality reduction
        """
        self.use_linguistic = use_linguistic
        self.use_sentiment = use_sentiment
        self.use_readability = use_readability
        self.use_liwc = use_liwc
        self.use_tfidf = use_tfidf
        self.max_tfidf_features = max_tfidf_features
        self.n_components = n_components
        
        # Initialize NLTK components
        self.sia = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
        
        # Initialize feature extractors
        self.tfidf = None
        self.svd = None
        
        # LIWC dictionary (placeholder - would be loaded from file)
        self.liwc_categories = {}
    
    def extract_all_features(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """Extract all configured features from a list of texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            Dictionary of feature matrices
        """
        features = {}
        
        # Extract basic text features
        if self.use_linguistic:
            features['linguistic'] = self.extract_linguistic_features(texts)
        
        # Extract sentiment features
        if self.use_sentiment:
            features['sentiment'] = self.extract_sentiment_features(texts)
        
        # Extract readability features
        if self.use_readability:
            features['readability'] = self.extract_readability_features(texts)
        
        # Extract TF-IDF features
        if self.use_tfidf:
            tfidf_features = self.extract_tfidf_features(texts)
            features['tfidf'] = tfidf_features
        
        # Extract LIWC features if enabled
        if self.use_liwc and self.liwc_categories:
            features['liwc'] = self.extract_liwc_features(texts)
        
        return features
    
    def extract_linguistic_features(self, texts: List[str]) -> np.ndarray:
        """Extract basic linguistic features from text.
        
        Args:
            texts: List of text documents
            
        Returns:
            Array of linguistic features
        """
        features = []
        
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                features.append([0] * 10)  # Default values for empty text
                continue
                
            # Basic text statistics
            text_length = len(text)
            num_chars = len(text.replace(" ", ""))
            num_words = len(text.split())
            num_sentences = len(sent_tokenize(text))
            
            # Word and character lengths
            avg_word_length = num_chars / max(1, num_words)
            avg_sentence_length = num_words / max(1, num_sentences)
            
            # Punctuation counts
            num_exclamations = text.count('!')
            num_questions = text.count('?')
            num_uppercase = sum(1 for c in text if c.isupper())
            
            # Count numbers
            numbers = re.findall(r'\d+', text)
            num_numbers = len(numbers)
            
            # Collect all features
            doc_features = [
                text_length,
                num_chars,
                num_words,
                num_sentences,
                avg_word_length,
                avg_sentence_length,
                num_exclamations,
                num_questions,
                num_uppercase,
                num_numbers
            ]
            
            features.append(doc_features)
        
        return np.array(features)
    
    def extract_sentiment_features(self, texts: List[str]) -> np.ndarray:
        """Extract sentiment-related features from text.
        
        Args:
            texts: List of text documents
            
        Returns:
            Array of sentiment features
        """
        features = []
        
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                features.append([0.0] * 7)  # Default neutral values
                continue
                
            # VADER sentiment analysis
            vader_scores = self.sia.polarity_scores(text)
            
            # TextBlob sentiment
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Sentiment features
            doc_features = [
                vader_scores['neg'],
                vader_scores['neu'],
                vader_scores['pos'],
                vader_scores['compound'],
                polarity,
                subjectivity,
                len([word for word in word_tokenize(text.lower()) if word in self.stop_words]) / max(1, len(word_tokenize(text)))
            ]
            
            features.append(doc_features)
        
        return np.array(features)
    
    def extract_readability_features(self, texts: List[str]) -> np.ndarray:
        """Extract readability features from text.
        
        Args:
            texts: List of text documents
            
        Returns:
            Array of readability features
        """
        features = []
        
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                features.append([0.0] * 5)  # Default values
                continue
                
            sentences = sent_tokenize(text)
            words = word_tokenize(text.lower())
            
            # Count syllables (approximate)
            def count_syllables(word):
                word = word.lower()
                count = 0
                vowels = "aeiouy"
                if word[0] in vowels:
                    count += 1
                for index in range(1, len(word)):
                    if word[index] in vowels and word[index - 1] not in vowels:
                        count += 1
                if word.endswith("e"):
                    count -= 1
                if word.endswith("le") and len(word) > 2 and word[-3] not in "aeiouy":
                    count += 1
                if count == 0:
                    count = 1
                return count
            
            # Calculate readability metrics
            num_sentences = len(sentences)
            num_words = len(words)
            num_syllables = sum(count_syllables(word) for word in words)
            
            # Avoid division by zero
            if num_sentences == 0 or num_words == 0:
                features.append([0.0] * 5)
                continue
            
            # Flesch Reading Ease
            avg_sentence_length = num_words / num_sentences
            avg_syllables_per_word = num_syllables / num_words
            flesch = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
            
            # Flesch-Kincaid Grade Level
            fk_grade = 0.39 * avg_sentence_length + 11.8 * avg_syllables_per_word - 15.59
            
            # SMOG Index
            if num_sentences >= 3:
                poly_syllables = sum(1 for word in words if count_syllables(word) >= 3)
                smog = 1.0430 * (30 * (poly_syllables / num_sentences)) ** 0.5 + 3.1291
            else:
                smog = 0.0
            
            # Coleman-Liau Index
            avg_letter_per_word = sum(len(word) for word in words) / num_words
            coleman_liau = 0.0588 * (avg_letter_per_word * 100) - 0.296 * (100 / num_sentences) - 15.8
            
            # Automated Readability Index (ARI)
            ari = 4.71 * (sum(len(word) for word in words) / num_words) + 0.5 * (num_words / num_sentences) - 21.43
            
            doc_features = [
                flesch,
                fk_grade,
                smog,
                coleman_liau,
                ari
            ]
            
            features.append(doc_features)
        
        return np.array(features)
    
    def extract_tfidf_features(self, texts: List[str], fit: bool = False) -> np.ndarray:
        """Extract TF-IDF features from text.
        
        Args:
            texts: List of text documents
            fit: Whether to fit the TF-IDF vectorizer
            
        Returns:
            Array of TF-IDF features
        """
        if self.tfidf is None:
            self.tfidf = TfidfVectorizer(
                max_features=self.max_tfidf_features,
                stop_words='english',
                ngram_range=(1, 2)
            )
            self.svd = TruncatedSVD(n_components=min(self.n_components, self.max_tfidf_features))
        
        try:
            if fit:
                tfidf_matrix = self.tfidf.fit_transform(texts)
                tfidf_reduced = self.svd.fit_transform(tfidf_matrix)
            else:
                tfidf_matrix = self.tfidf.transform(texts)
                tfidf_reduced = self.svd.transform(tfidf_matrix)
            return tfidf_reduced
        except Exception as e:
            print(f"Error in TF-IDF transformation: {e}")
            return np.zeros((len(texts), self.n_components))
    
    def extract_liwc_features(self, texts: List[str]) -> np.ndarray:
        """Extract LIWC-style features from text.
        
        Note: This is a placeholder. A real implementation would use a LIWC dictionary.
        
        Args:
            texts: List of text documents
            
        Returns:
            Array of LIWC features
        """
        # This is a simplified placeholder
        # In a real implementation, you would load a LIWC dictionary
        # and count word matches in each category
        return np.zeros((len(texts), 0))  # Return empty features for now
    
    def get_feature_names(self) -> List[str]:
        """Get names of all features.
        
        Returns:
            List of feature names
        """
        feature_names = []
        
        if self.use_linguistic:
            linguistic_names = [
                'text_length', 'num_chars', 'num_words', 'num_sentences',
                'avg_word_length', 'avg_sentence_length', 'num_exclamations',
                'num_questions', 'num_uppercase', 'num_numbers'
            ]
            feature_names.extend(linguistic_names)
        
        if self.use_sentiment:
            sentiment_names = [
                'vader_neg', 'vader_neu', 'vader_pos', 'vader_compound',
                'textblob_polarity', 'textblob_subjectivity', 'stopword_ratio'
            ]
            feature_names.extend(sentiment_names)
        
        if self.use_readability:
            readability_names = [
                'flesch', 'flesch_kincaid_grade', 'smog', 'coleman_liau', 'ari'
            ]
            feature_names.extend(readability_names)
        
        if self.use_tfidf and self.tfidf is not None:
            tfidf_names = [f'tfidf_{i}' for i in range(self.n_components)]
            feature_names.extend(tfidf_names)
        
        if self.use_liwc and self.liwc_categories:
            liwc_names = [f'liwc_{cat}' for cat in sorted(self.liwc_categories.keys())]
            feature_names.extend(liwc_names)
        
        return feature_names
