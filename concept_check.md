# Concept Check (write in your own words before submission)


1. Data leakage: Ensure you fit preprocessing inside pipelines and only on training data (use cross-validation).
2. Evaluation metrics: Use ROC AUC and Average Precision (PR AUC) for imbalanced classification; show CV mean and std.

3. Hyperparameter tuning: You can use RandomizedSearchCV inside nested CV; here we used sensible defaults for RandomForest.

4. Threshold selection: Choose based on business costs. We showed how to maximize F1 and how to select thresholds for a desired recall.

