# Product Review Sentiment Analysis

An interactive neural-network project for classifying English-language product reviews as **negative, neutral, or positive**. It combines learned word embeddings with TF-IDF n-grams and engineered text features, then exposes the trained classifier in a Streamlit interface.

[Streamlit app](https://nlp-by-nn.streamlit.app/) (the existing hosted link; availability may vary)

## What the app supports

- Single-review inference with per-class probabilities and a confidence score.
- Batch inference on a CSV: choose the review-text column and export predictions as a CSV.
- A dashboard showing predicted sentiment counts, percentages, and the most frequent sentiment.
- A view of text preprocessing for individual predictions.

## Architecture

```mermaid
flowchart LR
    A[Review text] --> B[Text cleaning]
    B --> C[Token indices and embedding]
    B --> D[Negation handling and TF-IDF]
    B --> E[Engineered text features]
    D --> F[Combined feature vector]
    E --> F
    C --> G[Hybrid MLP]
    F --> G
    G --> H[Softmax scores and class prediction]
    H --> I[Streamlit UI or CSV export]
```

The inference code uses a PyTorch MLP with hidden layers, batch normalization and dropout. The training script loads the English Amazon Reviews Multi dataset and remaps its five original labels into three sentiment classes.

## Run locally

From the repository root, with the model and preprocessing artifacts present:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For batch inference, upload a CSV with at least one text column, then select that column in the interface. Example:

```csv
review
"The product works well."
"Delivery was late and the product was broken."
"The product was acceptable."
```

## Repository structure

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, preprocessing, artifact loading and inference |
| `nlp_by_nn.py` | Colab-exported training and experimentation script |
| `requirements.txt` | Runtime dependencies |
| `ex3_sentiment_model.pth` | Saved PyTorch model |
| `*.pkl` | Saved vocabulary, label encoder, vectorizer, scaler and configuration |

## Evaluation and limitations

This is an educational NLP project; per-class softmax scores do not establish calibrated confidence, and the model's accuracy is not asserted here without a reproducible evaluation report. The training source is [SetFit/amazon_reviews_multi_en](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en). The preprocessing includes English-specific negation and word lists, so the project should not be represented as an Arabic sentiment classifier. The repository includes serialized model artifacts: load them only from trusted sources.
