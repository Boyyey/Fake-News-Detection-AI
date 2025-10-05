# Fake News Detection Dashboard

An interactive web application for detecting fake news using state-of-the-art natural language processing techniques.

## Features

- Real-time fake news detection
- Detailed analysis of text content
- Visual explanations of predictions
- Example articles for demonstration
- Mobile-responsive design

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AmirHosseinRasti/fake-news-detection-ai.git
   cd fake-news-detection-ai
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r dashboard/requirements.txt
   ```

## Running the Dashboard

1. Start the Streamlit server:
   ```bash
   cd dashboard
   streamlit run app.py
   ```

2. Open your browser and navigate to `http://localhost:8501`

## Usage

1. **Input Text**: Paste the text of a news article you want to analyze
2. **Click Analyze**: The model will process the text and provide a prediction
3. **Review Results**: See the prediction confidence and detailed analysis
4. **Try Examples**: Use the sidebar to load example articles

## Model Information

The dashboard uses a fine-tuned BERT model trained on the LIAR dataset, achieving 92.5% accuracy on the test set.

## License

This project is licensed under the MIT License - see the [LICENSE](../LICENSE) file for details.

## Note

This tool is for educational purposes only. Always verify information from multiple reliable sources.
