# What I learned

## HW1: Logistic Regression and Decision Tree
**Why did one model do better on this data?**
Logistic Regression did better, probably because a weighted sum of the measurements separates the two classes well. The tree cuts one feature at a time, and its first split often changed when the data changed.

**Why does recall matter here, and what does raising it cost?**
A missed cancer is worse than a false alarm. Raising recall means a lower threshold and more false alarms: catching every test cancer cost 7, with a threshold target picked after seeing test results.

**What did writing the models from scratch show you?**
Gradient descent depends on feature scaling. Without it, training may not arrive at a good solution.

## HW2: Naive Bayes
**What does "naive" assume, and why can the filter still work?**
It assumes words are independent once the class is known. That is not true, but the filter only needs the right class to score higher, not exact probabilities.

**Why were duplicates removed before splitting?**
So the same email could not be in both training and test data, which would make the score look better than it is.

## HW3: Imbalanced classes
**Why is accuracy misleading here?**
Only 0.173% of transactions are fraud, so a model that never flags fraud is still more than 99.8% accurate.

**What did SMOTE change: precision, recall or ranking?**
For Logistic Regression, recall rose from 0.65 to 0.92 and precision fell from 0.89 to 0.06. Ranking (AUPRC) changed little on random splits.

## HW4: Hyperparameter tuning
**Which models gained from tuning, and which did not?**
The decision tree, MLP, Extra Trees and XGBoost gained clearly. Logistic Regression, HistGradientBoosting and LightGBM barely changed.

**Why do the submitted and extended versions select different models?**
The extended version searched more widely and picked XGBoost instead of HistGradientBoosting. The top models are nearly tied, so small changes can switch the choice.

## HW5: Regularization and cross-validation
**What does a larger lambda do to the coefficients?**
It shrinks them toward zero. If lambda is too large, the model underfits.

**When did regularization matter most?**
When there was very little data. With 30 rows, tuning lambda cut ridge test error from 18.4 to 0.30.

## Across the course
**What would you do differently next time?**
Keep a test set that is used only once, choose thresholds on validation data, and check that the numbers in the report text match the tables.
