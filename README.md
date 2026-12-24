# Bankruptcy Risk Model

A Python program that estimates whether a company is at risk of bankruptcy within one year, using 64 financial figures such as debt, profit and sales ratios.

I made this as a learning project while studying AI and Data Science.

## Results

Tested once on 1,170 companies that were not used for training or for choosing settings:

| Measure | Result | Meaning |
|---|---|---|
| Recall | 87% | caught 71 of 82 bankruptcies |
| Precision | 42% | 71 of 169 alarms were right |

About 7% of the companies went bankrupt, so flagging companies at random would give a precision of about 7%.

![Precision and recall chart](precision_recall.png)

## How it works

1. Load the data and remove duplicate companies.
2. Split it: 60% for training, 20% for making choices, 20% for one final test.
3. Compare logistic regression with gradient boosting, and keep the better one.
4. Choose the alarm level that catches at least 80% of bankruptcies in the validation data, because missing one is usually worse than a false alarm.
5. Test once on the unseen companies and save the model.

## Run it

```
pip install -r requirements.txt
python train.py
python predict.py 10
```

## Limits

- The companies are Polish and the data covers 2000 to 2013, so the model may not work for other countries or today's economy.
- Missing values are strongly linked to bankruptcy here. That could be a real warning sign or a side effect of how the data was collected.
- Fewer than 100 bankrupt companies are in the test data, so the results are approximate.
- This is a learning project and should not be used for real lending decisions.

## Credits

- **Data:** Tomczak, S. (2016). *Polish Companies Bankruptcy* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F600
- **Inspiration:** [Bankruptcy prediction project by Kamile Yagci](https://github.com/kamileyagci/project-bankruptcy-prediction). The code here was written separately.
- **AI assistance:** the code was written with help from Claude, an AI assistant.
