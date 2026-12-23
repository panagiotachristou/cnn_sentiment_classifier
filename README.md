# CNN Sentiment Classifier

A PyTorch notebook for binary sentiment classification of movie reviews using stacked convolutional neural networks with 2-, 3-, and 4-word n-gram filters.

The project uses the Cornell Movie Review Polarity dataset and compares CNN architectures against baseline classifiers. It also includes residual connections, batch normalization, dropout, pretrained Google News Word2Vec embeddings, hyperparameter tuning, and final test metrics.

## Repository contents

- `Sentiment_with_CNN_Panagiota_Christou.ipynb` - main analysis and implementation notebook
- `data/review_polarity.tar.gz` - Cornell Movie Review Polarity dataset archive
- `Panagiota_Christou_CNN_Sentiment_Classifier.pdf` - written project report

## Run the notebook

The notebook is designed for Google Colab:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/panagiotachristou/cnn_sentiment_classifier/blob/main/Sentiment_with_CNN_Panagiota_Christou.ipynb)

To run locally:

```bash
python -m pip install --upgrade pip
python -m pip install "torch>=2.2" "gensim>=4.4,<5" scikit-learn numpy pandas matplotlib jupyter
jupyter notebook Sentiment_with_CNN_Panagiota_Christou.ipynb
```

The notebook installs the required packages and verifies the bundled dataset archive before extracting it.

## Model

The CNN converts tokenized reviews into pretrained 300-dimensional Word2Vec embeddings, applies Conv1D n-gram blocks, and uses global max pooling to produce a positive or negative prediction.

The tuned multi-kernel configuration uses n-gram sizes `[2, 3, 4]`, one convolutional layer, 128 filters, and dropout `0.3`.