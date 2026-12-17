# 1.1 Business Understanding

## Problem statement

Telecom customers have many operators to choose from and can switch easily, so churn is common in the industry. Each customer who leaves takes their recurring monthly revenue with them.

The IBM Telco dataset shows the size of the problem:

| Measure | Value |
|---|---|
| Customers | 7,043 |
| Customers who churned | 1,869 (26.5%) |
| Total monthly charges | $456,117 |
| Monthly charges of churned customers | $139,131 (30.5% of the total) |
| Average monthly charge, churned vs retained | $74.44 vs $61.27 |
| Median tenure, churned vs retained | 10 months vs 38 months |

Churned customers paid more than average and left early. Churn is also concentrated in certain groups: 42.7% of month-to-month customers churned, compared with 2.8% of customers on two-year contracts.

**Goal:** use a customer's profile, services and billing details to estimate how likely they are to churn, so that the company can act before they leave. This is a binary classification problem with `Churn` (Yes/No) as the target.

## Stakeholder decision

**Stakeholder:** the customer retention team.

**Decision:** which current customers should receive a retention offer, such as a temporary discount or a move to a longer contract?

**How the model is used:**

1. The model gives each customer a churn probability.
2. Customers above a chosen threshold go on a contact list, highest risk first.
3. The retention team contacts them with an offer.

Without a model, the team must either contact everyone, which wastes offers on customers who would have stayed, or wait until customers leave.

The model shows who is at risk. It does not prove why they leave, or that an offer will keep them. That would need a controlled trial.

## Cost asymmetry

The model can be wrong in two ways, and the costs are not equal.

| Error | What happens | Cost |
|---|---|---|
| False negative | A customer who will churn is missed and gets no offer | The chance to save their revenue is lost |
| False positive | A loyal customer gets an offer they did not need | The cost of the offer |

The dataset contains no cost data, so the estimate below uses these assumptions:

| Assumption | Value |
|---|---|
| Cost of one retention offer | $50 |
| Share of churners who stay after an offer | 30% |
| Extra time a saved customer stays | 12 months |

- **Expected revenue saved per churner contacted:** 30% x 12 x $74.44 = **$268**
- **Cost of a false negative:** $268 - $50 = **$218**
- **Cost of a false positive:** **$50**

Missing a churner therefore costs about **4.4 times** as much as an unnecessary offer. An offer is worthwhile when the churn probability is above $50 / $268 = **0.19**, well below the usual 0.5 threshold.

These figures use revenue, not profit, and would need to be confirmed by the business.

## Primary metrics

| Metric | Role | Why it is used |
|---|---|---|
| Recall (churn class) | Primary | Share of churners found. Missed churners are the costlier error. |
| Precision (churn class) | Limit | Share of contacted customers who would churn. Stops the model from flagging everyone. |
| F2 score | Compares the two models at their thresholds | Combines both and favours recall, in line with the cost ratio. |
| ROC-AUC and PR-AUC | Compare the two models across all thresholds | Measure how well customers are ranked by risk. |

Accuracy is not a primary metric because the classes are imbalanced. A model that predicts "no churn" for everyone would be 73.5% accurate and find no churners.

## Success target

The selected model must meet all of these on the 30% test set:

| Metric | Target | Contacting everyone |
|---|---|---|
| Recall | at least 0.80 | 1.00 |
| Precision | at least 0.45 | 0.27 |
| F2 score | at least 0.70 | 0.64 |
| ROC-AUC | at least 0.80 | 0.50 |

**Why these are realistic:** a quick logistic regression, cross-validated on the 70% training set only, reached a recall of 0.86, precision of 0.48, F2 of 0.74 and ROC-AUC of 0.84 at a threshold of 0.20.

**Business value:** the 30% test set has 2,113 customers, of whom about 561 churned. Under the cost assumptions above, a model that just meets the recall and precision targets has a net value of about $70,000, compared with about $45,000 for contacting everyone.

The threshold is chosen using the training data only. The test set is used once, for the final evaluation.
