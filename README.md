# ISY503 Sentiment Analysis of Customer Reviews

Group project for ISY503 Intelligent Systems, Torrens University Australia.

## Group members
- Midhulakshana Yogarajah (A00217514)
- Siddhanta Karki (A00209239)
- Kevin Mugambi Mutethia (A00148200)

## What it does
A neural network that reads a customer review and decides if it is positive or negative.
It was trained on 8,000 product reviews from the Multi-Domain Sentiment Dataset
(books, dvd, electronics, kitchen and housewares).

Final test accuracy: 82.46%

## Files
- train_model.py : loads the data, cleans it, trains the model, saves it
- app.py : a simple web app where you type a review and get the result
- sentiment_model.keras : the trained model (created by train_model.py)
- tokenizer.pickle : the word dictionary (created by train_model.py)
- requirements.txt : the Python packages needed

## How to run it
1. Install the packages: pip install -r requirements.txt
2. Train the model: python train_model.py
3. Start the web app: python app.py
4. Open the link shown in the console (http://127.0.0.1:7860) in your browser

## Dataset
Multi-Domain Sentiment Dataset (Blitzer, Dredze and Pereira, 2007)
http://www.cs.jhu.edu/~mdredze/datasets/sentiment/

Contribution by Kevin Mugambi: presentation of results, live demo, and conclusion sections
Contribution by Siddhanta Karki: presentation of data preparation, model and training sections
