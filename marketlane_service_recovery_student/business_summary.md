# MarketLane business summary

## Recommendation
Treat the logistic score as an offline candidate for review prioritization only if it improves on the transparent rule benchmark. It estimates purchase propensity, not the causal effect of outreach.

## Results
The model table has 79,470 eligible customer-months across 18 months, including 29,261 purchasing customer-months (36.8%). Held-out Oct-Dec 2025 AUC is 0.586; precision at threshold 0.5 is 0.618, recall 0.058. Pooled top-900 purchase rates are 60.1% for model ranking and 51.8% for the rule ranking, versus 41.9% overall.

## Concrete observations
November/December 2024 had 743 customers purchasing in both months, 881 in December only and 866 in November only. Eligible source orders reconcile to 39,688. Outreach attempts cost INR 300 each, with maximum INR 270,000 monthly capacity.

## Caveats
Synthetic data; nonrandom outreach assignment; dependent customer-months; selectively observed feedback; and retrospective status timing constrain inference. Pooled top-900 covers three holdout months, not monthly operations. Deployment is out of scope.
