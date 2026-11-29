# Brainstorm v2: what would make this project stronger?

v1 answered the assignment (ridge and L2 logistic regression, library vs scratch, repeated CV). v2 asks a different question: **what would a sceptical reviewer ask next?** Each idea below was scored on value, cost and risk. Chosen ideas are implemented in `advanced.py`.

| # | Idea | Reviewer question it answers | Decision |
|---|------|------------------------------|----------|
| 1 | Elastic net from scratch | "Ridge keeps every feature; does sparsity cost accuracy?" | **Done**: matches scikit-learn to 9e-12 |
| 2 | Split-conformal prediction intervals | "Your point predictions are fine, but how sure are you?" | **Done**: 80/90/95% targets, 200 random splits |
| 3 | Group-conditional (Mondrian) conformal | "Is that coverage true for smokers too?" | **Done**: fixes a real under-coverage |
| 4 | Bootstrap selection stability | "Which features survive resampling?" | **Done**: 200 bootstraps, lasso vs elastic net |
| 5 | Subgroup error audit in dollars | "Who does the model get wrong?" | **Done**: sex, smoker, region, age band |
| 6 | Gradient boosting baseline | "Would a non-linear model beat ridge?" | Deferred: outside the regularisation theme |
| 7 | Bayesian ridge / posterior | "What is the prior behind lambda?" | Deferred: covered in the notes as MAP view |
| 8 | Fairness constraint on sex and region | "Should these features be used at all?" | Deferred: needs a policy decision, so audit only |
| 9 | Streamlit demo | "Can I try it?" | Deferred: adds a server dependency |

## Findings that changed the story
1. **Plain conformal intervals are valid on average but unfair to smokers.** At the 80% target, overall coverage is 80.1% but smokers get only 62.3% (non-smokers 84.7%). The residual spread of smokers is larger, and one pooled quantile hides it. Mondrian conformal (a separate quantile per group) restores 81.1% / 80.3%.
2. **Sparsity is nearly free but unstable.** Lasso and elastic net match ridge on test MSE (within 1%), yet `region_northwest` is selected in only 11% of lasso bootstraps and `region_southwest` in 54%. Elastic net stabilises the correlated region dummies (91% for southwest). Age, BMI, children and smoker are always selected.
3. **The error is concentrated.** Smokers have a mean absolute error of about $11,400 against $2,100 for non-smokers, and the model over-predicts smokers and under-predicts non-smokers. The interaction between smoker and BMI that the degree-2 features capture is the reason `poly2` wins in v1.

## Honest limits
- Conformal validity assumes exchangeable rows. The dataset has no time or household structure, but a deployment shift would break it.
- The audit shows disparity in error, not a cause. Region may proxy for cost of care.
- The elastic-net grid uses 5-fold CV on the training split only; it was not repeated 10 times as in the main study.
