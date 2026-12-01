# Methodology

## Unit of analysis
A customer at a historical snapshot date.

## Features
Features are calculated using valid purchases in the 365 days before and including the cutoff date:
recency, frequency, monetary, average order value, quantity, product diversity, tenure and average gap between orders.

## Targets
- Churn: no valid purchase in the 90 days after cutoff.
- 90-day CLV proxy: sum of valid purchase revenue in the 90 days after cutoff.

## Split
Snapshots are ordered chronologically. Earlier snapshot dates train the model, the penultimate date validates model selection, and the latest eligible date is the final test set.

## Caveats
The churn label is an inactivity proxy. The CLV target is 90-day revenue, not true lifetime profit. The historical dataset is limited to the dates available in UCI Online Retail II.
