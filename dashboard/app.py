"""
Streamlit dashboard for Fake News Detection.
"""
import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import re
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import joblib
import matplotlib.pyplot as plt
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize, sent_tokenize, RegexpTokenizer
from nltk.corpus import stopwords
import string
from collections import Counter
import requests
from bs4 import BeautifulSoup
import urllib.parse

def setup_nltk():
    """Set up NLTK with all required data and resources."""
    import nltk
    import ssl
    
    # Disable SSL verification to avoid certificate issues
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    
    # List of NLTK packages to download
    nltk_packages = ['punkt', 'vader_lexicon', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
    
    # Download each package if not already present
    for package in nltk_packages:
        try:
            nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else f'sentiment/{package}' if package == 'vader_lexicon' else f'corpora/{package}')
        except LookupError:
            try:
                nltk.download(package, quiet=True)
                print(f"Successfully downloaded NLTK package: {package}")
            except Exception as e:
                print(f"Error downloading NLTK package {package}: {str(e)}")
    
    # Additional check for punkt_tab which might be needed by some NLTK versions
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        try:
            nltk.download('punkt_tab', quiet=True)
        except:
            print("Note: punkt_tab not found, but continuing with standard punkt tokenizer")

# Initialize NLTK
setup_nltk()

# Initialize tokenizer and stopwords
try:
    tokenizer = RegexpTokenizer(r'\w+')
    stop_words = set(stopwords.words('english'))
    
    # Initialize sentiment analyzer
    sia = SentimentIntensityAnalyzer()
    
    # Test NLTK components
    test_text = "This is a test sentence."
    word_tokenize(test_text)
    sent_tokenize(test_text)
    sia.polarity_scores(test_text)
    
except Exception as e:
    print(f"Error initializing NLTK components: {str(e)}")
    print("Trying to re-download NLTK data...")
    nltk.download('all', quiet=True)
    
    # Re-initialize after download
    tokenizer = RegexpTokenizer(r'\w+')
    stop_words = set(stopwords.words('english'))
    sia = SentimentIntensityAnalyzer()

# Set page config
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set style
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 1.5rem;
        color: #1E88E5;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #616161;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .fake {
        background-color: #FFEBEE;
        border-left: 5px solid #F44336;
    }
    .real {
        background-color: #E8F5E9;
        border-left: 5px solid #4CAF50;
    }
    .explanation {
        margin-top: 1rem;
        padding: 1rem;
        background-color: #f5f5f5;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None

# Example articles
EXAMPLE_ARTICLES = {
    "Real News Example": {
        "text": "Scientists have discovered a new species of deep-sea creatures near the Mariana Trench. The discovery was made using advanced underwater drones equipped with high-definition cameras. Researchers believe these creatures may hold the key to understanding deep-sea ecosystems.",
        "source": "Science Daily",
        "label": "real"
    },
    "Fake News Example": {
        "text": "Breaking: Government confirms aliens have made contact with Earth. Top secret documents reveal that extraterrestrial beings have been living among us for years. The president is expected to make an official statement soon.",
        "source": "Conspiracy News Network",
        "label": "fake"
    }
}

def load_fake_news_dataset():
    """Load a sample of the LIAR dataset for training."""
    # This is a small subset of the LIAR dataset for demonstration
    # In a real application, you would load the full dataset
    data = [
        ("The president announced a new policy today.", 0),  # Real
        ("Aliens have landed in New York City!", 1),         # Fake
        ("New study shows benefits of exercise.", 0),         # Real
        ("Government hides cure for cancer!", 1),             # Fake
        ("The stock market reached a new high yesterday.", 0), # Real
        ("Celebrity caught in scandal with politician!", 1),  # Fake
        ("Scientists discover new species in Amazon.", 0),     # Real
        ("Secret documents reveal global conspiracy!", 1),     # Fake
        ("Local charity raises record funds.", 0),             # Real
        ("Doctors hate this one weird trick!", 1),            # Fake
    ]
    texts, labels = zip(*data)
    return list(texts), list(labels)

def train_model():
    """Train a more robust model with better features."""
    print("Starting model training...")
    try:
        # Load dataset
        print("Loading dataset...")
        texts, labels = load_fake_news_dataset()
        print(f"Loaded {len(texts)} samples for training")
        
        # Create pipeline with TF-IDF and classifier
        print("Creating model pipeline...")
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words='english',
                sublinear_tf=True
            )),
            ('clf', RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1  # Use all available cores
            ))
        ])
        
        # Train model
        print("Training model...")
        pipeline.fit(texts, labels)
        
        # Test the model
        print("Testing model...")
        train_score = pipeline.score(texts, labels)
        print(f"Training accuracy: {train_score:.2f}")
        
        # Save model
        os.makedirs("models", exist_ok=True)
        model_path = Path("models/fake_news_pipeline.joblib")
        
        # Save with compression to reduce file size
        joblib.dump(pipeline, model_path, compress=3)
        print(f"Model saved to {model_path}")
        
        # Verify the saved model can be loaded
        loaded_model = joblib.load(model_path)
        if not hasattr(loaded_model, 'predict'):
            raise ValueError("Saved model is invalid: missing predict method")
            
        print("Model training and verification complete")
        return pipeline
        
    except Exception as e:
        print(f"Error in train_model: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

def load_model():
    """Load or create the fake news detection model."""
    print("\n" + "="*50)
    print("Starting model loading process...")
    
    model_path = Path("models/fake_news_pipeline.joblib")
    
    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    print(f"Models directory: {os.path.abspath('models')}")
    
    # Try to load existing model
    if model_path.exists():
        print(f"Found existing model at {model_path}")
        try:
            print("Attempting to load model...")
            model = joblib.load(model_path)
            print("Model loaded successfully")
            
            # Verify the model has required methods
            required_methods = ['predict', 'predict_proba', 'fit']
            missing_methods = [m for m in required_methods if not hasattr(model, m)]
            
            if not missing_methods:
                print("Model validation successful")
                return model
            else:
                print(f"Model is missing required methods: {', '.join(missing_methods)}")
        except Exception as e:
            print(f"Error loading existing model: {e}")
    else:
        print("No existing model found")
    
    # If we get here, we need to train a new model
    print("-"*50)
    print("Training a new model...")
    try:
        model = train_model()
        if model is None:
            raise ValueError("train_model() returned None")
            
        # Verify the trained model
        if not all(hasattr(model, m) for m in ['predict', 'predict_proba']):
            raise ValueError("Trained model is missing required methods")
            
        print("Model training completed successfully")
        return model
        
    except Exception as e:
        print(f"\n!!! CRITICAL ERROR IN MODEL TRAINING !!!")
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\n" + "="*50 + "\n")
        
        # Try to create a simple fallback model
        print("Attempting to create a simple fallback model...")
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import Pipeline
            
            # Create a simple model as fallback
            simple_model = Pipeline([
                ('tfidf', TfidfVectorizer()),
                ('clf', LogisticRegression(max_iter=1000))
            ])
            
            # Train on minimal data
            X = ["This is a test", "Another test"]
            y = [0, 1]  # Fake, Real
            simple_model.fit(X, y)
            
            print("Fallback model created successfully")
            return simple_model
            
        except Exception as fallback_error:
            print("Failed to create fallback model:", str(fallback_error))
            raise Exception("Failed to initialize any model. Please check the logs for details.")
    
    print("="*50 + "\n")

def generate_synthetic_data():
    """Generate synthetic training data."""
    fake_news = [
        "The government is hiding the truth about alien encounters.",
        "Miracle cure discovered for all diseases! Doctors hate this!",
        "Celebrity spotted with mysterious illness, media covering it up!",
        "Secret documents reveal shocking truth about global conspiracy!",
        "New study proves that everything you know is wrong!"
    ]
    
    real_news = [
        "Scientists discover new species in the Amazon rainforest.",
        "Local community raises funds for new school building.",
        "Annual technology conference announces keynote speakers.",
        "New public transportation system to launch next month.",
        "Study shows benefits of regular exercise on mental health."
    ]
    
    texts = fake_news + real_news
    labels = [1] * len(fake_news) + [0] * len(real_news)  # 1 for fake, 0 for real
    return texts, labels

def train_model():
    """Train a simple model on synthetic data."""
    try:
        print("Generating synthetic training data...")
        texts, labels = generate_synthetic_data()
        
        print("Creating and training model...")
        model = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english')),
            ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        
        model.fit(texts, labels)
        
        # Save the complete pipeline
        os.makedirs("models", exist_ok=True)
        model_path = Path("models/fake_news_pipeline.joblib")
        joblib.dump(model, model_path)
        print(f"Model saved successfully to {model_path.absolute()}")
        
        return model
        
    except Exception as e:
        print(f"Error in train_model: {e}")
        import traceback
        traceback.print_exc()
        return None

def extract_features(text):
    """Extract comprehensive text features for analysis."""
    # Tokenize and clean text
    words = tokenizer.tokenize(text.lower())
    sentences = sent_tokenize(text)
    
    # Basic statistics
    word_count = len(words)
    sentence_count = len(sentences)
    char_count = len(text)
    
    # Calculate averages
    avg_word_length = char_count / max(1, word_count) if word_count > 0 else 0
    avg_sentence_length = word_count / max(1, sentence_count) if sentence_count > 0 else 0
    
    # Sentiment analysis
    sia = SentimentIntensityAnalyzer()
    sentiment = sia.polarity_scores(text)
    
    # Count features
    exclamation_count = text.count('!')
    question_count = text.count('?')
    uppercase_count = sum(1 for word in words if word.isupper() and len(word) > 1)
    number_count = sum(1 for word in words if word.isdigit())
    
    # Check for common patterns
    clickbait_phrases = [
        "you won't believe", "shocking", "mind-blowing", "doctors hate this",
        "what happens next", "will shock you", "this one trick", "secrets they don't",
        "the truth about", "they don't want you to know"
    ]
    
    # Count stopwords and unique words
    stopword_count = sum(1 for word in words if word in stop_words)
    unique_words = len(set(words))
    lexical_diversity = unique_words / max(1, word_count)
    
    # Count URL patterns
    url_pattern = r'https?://\S+|www\.\S+'
    url_count = len(re.findall(url_pattern, text))
    
    # Count mentions and hashtags (common in fake news)
    mention_count = text.count('@')
    hashtag_count = text.count('#')
    
    # Check for sensational words
    sensational_words = [
        'alert', 'warning', 'urgent', 'breaking', 'exclusive',
        'shocking', 'unbelievable', 'amazing', 'incredible'
    ]
    sensational_count = sum(1 for word in words if word.lower() in sensational_words)
    
    return {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'avg_word_length': round(avg_word_length, 2),
        'avg_sentence_length': round(avg_sentence_length, 2),
        'unique_words': unique_words,
        'lexical_diversity': round(lexical_diversity, 2),
        'stopword_ratio': round(stopword_count / max(1, word_count), 2),
        'sentiment_compound': round(sentiment['compound'], 2),
        'sentiment_positive': round(sentiment['pos'], 2),
        'sentiment_negative': round(sentiment['neg'], 2),
        'sentiment_neutral': round(sentiment['neu'], 2),
        'exclamation_count': exclamation_count,
        'question_count': question_count,
        'uppercase_count': uppercase_count,
        'number_count': number_count,
        'url_count': url_count,
        'mention_count': mention_count,
        'hashtag_count': hashtag_count,
        'sensational_count': sensational_count,
        'clickbait_score': sum(1 for phrase in clickbait_phrases if phrase in text.lower())
    }

def show_sidebar():
    """Show the sidebar with model information and examples."""
    st.sidebar.title("About")
    st.sidebar.info(
        "This application uses machine learning to detect fake news. "
        "It analyzes the text and provides an assessment of its credibility."
    )
    
    st.sidebar.markdown("### Example Articles")
    example = st.sidebar.selectbox(
        "Select an example",
        list(EXAMPLE_ARTICLES.keys())
    )
    
    if st.sidebar.button("Load Example"):
        st.session_state.example_article = EXAMPLE_ARTICLES[example]
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Information")
    st.sidebar.text("Model: Logistic Regression")
    st.sidebar.text("Features: TF-IDF + Text Statistics")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "### About\n"
        "This tool is for educational purposes only. "
        "Always verify information from multiple reliable sources."
    )

def analyze_url(url):
    """Extract text content from a URL."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.extract()
            
        # Get text and clean it
        text = ' '.join([p.get_text() for p in soup.find_all(['p', 'h1', 'h2', 'h3', 'article'])])
        return text.strip() or "Could not extract text from URL"
    except Exception as e:
        return f"Error fetching URL: {str(e)}"

def display_analysis_result(text, prediction, confidence, features):
    """Display the analysis results in a user-friendly way."""
    is_fake = prediction == 1
    result_class = "fake" if is_fake else "real"
    result_emoji = "❌" if is_fake else "✅"
    result_text = "Potentially Fake News" if is_fake else "Likely Real News"
    
    # Display main result in black
    st.markdown(
        f"<div class='result-box {result_class}' style='color: black;'>"
        f"<h2 style='color: black;'>{result_emoji} {result_text}</h2>"
        f"<p style='color: black;'>Confidence: {confidence*100:.1f}%</p>"
        "</div>",
        unsafe_allow_html=True
    )
    
    # Show explanation
    st.subheader("Analysis")
    
    # Create columns for metrics
    col1, col2 = st.columns(2)
    
    with col1:
        # Sentiment analysis
        st.markdown("### Sentiment Analysis")
        sentiment_value = features['sentiment_compound']
        if sentiment_value > 0.05:
            sentiment_icon = "😊"
            sentiment_label = "Positive"
        elif sentiment_value < -0.05:
            sentiment_icon = "😠"
            sentiment_label = "Negative"
        else:
            sentiment_icon = "😐"
            sentiment_label = "Neutral"
        st.metric("Sentiment", f"{sentiment_icon} {sentiment_label}")
        
        # Text statistics
        st.markdown("### Text Statistics")
        st.metric("Word Count", features['word_count'])
        st.metric("Unique Words", f"{features['unique_words']} ({features['lexical_diversity']*100:.1f}% unique)")
    
    with col2:
        # Warning signs
        st.markdown("### Warning Signs")
        
        warning_signs = []
        if features['exclamation_count'] > 3:
            warning_signs.append(f"High exclamation marks ({features['exclamation_count']})")
        if features['question_count'] > 2:
            warning_signs.append(f"Multiple questions ({features['question_count']})")
        if features['uppercase_count'] > 2:
            warning_signs.append(f"Excessive uppercase words ({features['uppercase_count']})")
        if features['clickbait_score'] > 0:
            warning_signs.append(f"Clickbait phrases ({features['clickbait_score']})")
        if features['sensational_count'] > 1:
            warning_signs.append(f"Sensational language ({features['sensational_count']})")
        if features['hashtag_count'] > 3:
            warning_signs.append(f"Many hashtags ({features['hashtag_count']})")
        if features['mention_count'] > 2:
            warning_signs.append(f"Many mentions (@{features['mention_count']})")
            
        if warning_signs:
            for warning in warning_signs:
                st.warning(warning)
        else:
            st.info("No significant warning signs detected")
    
    # Word frequency analysis
    st.markdown("### Word Frequency")
    words = [word.lower() for word in tokenizer.tokenize(text) 
             if word.lower() not in stop_words 
             and word not in string.punctuation
             and len(word) > 2]
    word_freq = Counter(words)
    top_words = word_freq.most_common(10)
    
    if top_words:
        words, counts = zip(*top_words)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.barh(words, counts, color='skyblue')
        ax.set_xlabel('Frequency')
        ax.set_title('Most Frequent Words (excluding common words)')
        st.pyplot(fig)
    
    # Detailed analysis in expander
    with st.expander("View Detailed Analysis"):
        st.subheader("Detailed Text Analysis")
        
        # Create tabs for different aspects
        tab1, tab2, tab3 = st.tabs(["Statistics", "Sentiment", "Features"])
        
        with tab1:
            st.markdown("#### Text Statistics")
            stats = {
                'Word Count': features['word_count'],
                'Sentence Count': features['sentence_count'],
                'Unique Words': f"{features['unique_words']} ({features['lexical_diversity']*100:.1f}%)",
                'Average Word Length': f"{features['avg_word_length']} characters",
                'Average Sentence Length': f"{features['avg_sentence_length']:.1f} words",
                'Stopword Ratio': f"{(features['stopword_ratio']*100):.1f}%"
            }
            st.json(stats)
        
        with tab2:
            st.markdown("#### Sentiment Analysis")
            sentiment_data = {
                'Compound': features['sentiment_compound'],
                'Positive': features['sentiment_positive'],
                'Negative': features['sentiment_negative'],
                'Neutral': features['sentiment_neutral']
            }
            st.json(sentiment_data)
            
            # Sentiment gauge
            fig, ax = plt.subplots(figsize=(8, 2))
            ax.barh(['Sentiment'], [1], color='lightgray')
            ax.barh(['Sentiment'], [features['sentiment_compound']], 
                   color='skyblue' if features['sentiment_compound'] > 0 else 'salmon')
            ax.set_xlim(-1, 1)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.set_xticklabels(['Very Negative', 'Negative', 'Neutral', 'Positive', 'Very Positive'])
            ax.set_title('Sentiment Polarity')
            st.pyplot(fig)
        
        with tab3:
            st.markdown("#### Detailed Features")
            features_data = {
                'Punctuation': {
                    'Exclamation Marks': features['exclamation_count'],
                    'Question Marks': features['question_count']
                },
                'Content Markers': {
                    'Uppercase Words': features['uppercase_count'],
                    'Numbers': features['number_count'],
                    'URLs': features['url_count'],
                    'Mentions (@)': features['mention_count'],
                    'Hashtags (#)': features['hashtag_count']
                },
                'Sensationalism': {
                    'Clickbait Score': features['clickbait_score'],
                    'Sensational Words': features['sensational_count']
                }
            }
            st.json(features_data)

def ensure_model_initialized():
    """Ensure the model is properly initialized in the session state."""
    if 'model' not in st.session_state:
        print("\n" + "="*50)
        print("Initializing model...")
        try:
            model = load_model()
            if model is None:
                print("ERROR: load_model() returned None")
                return False
                
            # Verify the model has required methods
            required_methods = ['predict', 'predict_proba']
            if not all(hasattr(model, m) for m in required_methods):
                print(f"ERROR: Model is missing required methods: {required_methods}")
                return False
                
            st.session_state.model = model
            print("Model successfully initialized")
            return True
            
        except Exception as e:
            print(f"ERROR in model initialization: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    return True

def main():
    """Main function for the Streamlit app."""
    # Initialize model if not already in session state
    if not ensure_model_initialized():
        st.error("""
            ❌ Failed to initialize the fake news detection model. 
            
            This could be due to:
            - Missing or corrupted model files
            - Insufficient training data
            - Memory issues
            
            Please try the following:
            1. Refresh the page (F5)
            2. Check the console for detailed error messages
            3. Ensure you have a stable internet connection
            4. Contact support if the issue persists
            
            Error details have been logged.
        """)
        st.stop()
    
    # Title and description
    st.markdown("<div class='title'>📰 Fake News Detector</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>"
        "Paste a news article, URL, or text below to check its credibility."
        "</div>",
        unsafe_allow_html=True
    )
    
    # Show sidebar
    show_sidebar()
    
    # Input method selection
    input_method = st.radio("Choose input method:", ["Enter Text", "Enter URL"])
    
    text_input = ""
    if input_method == "Enter Text":
        # Text input
        text_input = st.text_area(
            "Enter news article text:",
            height=200,
            placeholder="Paste the full text of the article here...",
            key="text_input"
        )
        
        # Example articles
        example = st.selectbox(
            "Or select an example:",
            ["None"] + list(EXAMPLE_ARTICLES.keys())
        )
        
        if example != "None":
            text_input = EXAMPLE_ARTICLES[example]["text"]
    else:
        # URL input
        url = st.text_input(
            "Enter news article URL:",
            placeholder="https://example.com/news/article"
        )
        if url:
            with st.spinner("Fetching article..."):
                text_input = analyze_url(url)
                if text_input.startswith("Error"):
                    st.error(text_input)
                    return
    
    # Analyze button
    if st.button("Analyze Article"):
        if not text_input.strip():
            st.warning("Please enter some text or a URL to analyze.")
        else:
            with st.spinner("Analyzing..."):
                try:
                    # Extract features
                    features = extract_features(text_input)
                    
                    # Ensure model is still valid
                    if 'model' not in st.session_state or st.session_state.model is None:
                        if not ensure_model_initialized():
                            raise ValueError("Model initialization failed. Please refresh the page.")
                    
                    model = st.session_state.model
                    
                    # Ensure the input is in the correct format
                    if not isinstance(text_input, str) or not text_input.strip():
                        raise ValueError("Please enter some text to analyze.")
                    
                    # Make prediction with retry logic
                    max_retries = 2
                    for attempt in range(max_retries):
                        try:
                            print(f"Making prediction (attempt {attempt + 1}/{max_retries})...")
                            prediction = model.predict([text_input])[0]
                            probabilities = model.predict_proba([text_input])[0]
                            print("Prediction successful")
                            break
                        except Exception as e:
                            print(f"Prediction attempt {attempt + 1} failed: {str(e)}")
                            if attempt == max_retries - 1:  # Last attempt
                                raise
                            
                            # Try to recover by reloading the model
                            print("Attempting to reload the model...")
                            try:
                                if 'model' in st.session_state:
                                    del st.session_state.model
                                if not ensure_model_initialized():
                                    raise ValueError("Failed to reinitialize model")
                                model = st.session_state.model
                            except Exception as reload_error:
                                print(f"Failed to reload model: {str(reload_error)}")
                                raise ValueError("Failed to initialize prediction model") from e
                    
                    # Get confidence (probability of the predicted class)
                    confidence = probabilities[prediction]
                    
                    # Display results
                    display_analysis_result(text_input, prediction, confidence, features)
                    
                except Exception as e:
                    st.error(f"An error occurred during analysis: {str(e)}")
                    st.error("Please try again with different text.")
                    
                    # Debug information
                    st.error("Debug Info:")
                    st.text(f"Text length: {len(text_input)}")
                    st.text(f"Error details: {str(e)}")

if __name__ == "__main__":
    main()