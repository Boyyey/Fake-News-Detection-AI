# Fake News Detection AI

A robust fake news detection system with explainable AI components and an interactive Streamlit dashboard.

## Features
- Article-level fake news detection
- Claim verification with evidence retrieval
- Explainable AI with attention visualization
- Interactive Streamlit dashboard
- Model evaluation and monitoring

## Installation

```bash
# Clone the repository
git clone https://github.com/boyyey/fake-news-detection-ai.git
cd fake-news-detection-ai

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Running the Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

### Training the Model
```bash
python src/train.py --config configs/training_config.yaml
```

## Project Structure
```
fake-news-detection-ai/
├── LICENSE
├── README.md
├── .gitignore
├── data/
│   ├── raw/           # Raw datasets
│   └── processed/     # Processed datasets
├── src/               # Source code
│   ├── data/          # Data processing
│   ├── models/        # Model definitions
│   ├── utils/         # Utility functions
│   └── train.py       # Training script
├── dashboard/         # Streamlit app
├── notebooks/         # Jupyter notebooks for EDA
└── tests/             # Test files
```

## License
MIT © 2025 AmirHosseinRasti
