# Predicting Teen Depression from Daily Behaviors

**DATASCI 347 Final Project**: Ken, Rohan, Chelsea, Felix

## Abstract

We study whether combinations of social media use, sleep, stress, and anxiety can identify teenagers at risk of depression. Using a Kaggle dataset of 1,200 teens aged 13–19, we compare linear models (logistic regression, LDA, Lasso) with tree-based models (decision tree, bagging, random forest, boosting). Because only 31 teens (2.6%) are depressed, we use stratified cross-validation and evaluate models with AUC and the number of depressed teens caught instead of accuracy. Every model relies on the same four factors, and tree-based models perform best: boosting catches 29 of 31 depressed teens with no false alarms, and a single decision tree recovers the risk pattern as a four-condition rule.

## Repository Structure

| File or folder | Contents |
|---|---|
| README.md | Project documentation (this file) |
| FinalProject.ipynb | All code: data cleaning, EDA, models, and model comparison |
| data/raw/Teen_Mental_Health_Dataset.csv | Raw data from Kaggle |
| data/processed/clean.csv | Encoded data, written by the notebook |
| figures/ | Plots used in this README, written by the notebook |
| required-libraries.txt | Python packages needed to run the notebook |

## How to Run

1. Clone this repository and install the required packages with `pip install -r required-libraries.txt`.
2. Open FinalProject.ipynb in Jupyter or Google Colab.
3. The notebook currently reads and writes files in our team's Google Drive. To run it from this repository, skip the Drive mount cell and change the file paths in the data-loading and saving cells to data/raw/Teen_Mental_Health_Dataset.csv and data/processed/clean.csv, and set FIG to "figures/".
4. Run all cells from top to bottom. The full run takes about 20 minutes, mostly for the boosting grid search.

All randomness is fixed with random_state = 0, so the results below are reproducible.

## Introduction

### The Problem

In 2024, about 1 in 6 U.S. teens aged 12–17 (15.4%, or 3.8 million) had a major depressive episode (SAMHSA, 2025). In 2025, 1 in 3 high school students felt sad or hopeless almost every day for two weeks or more (CDC, 2026). Teen depression isn’t a weakness or something that can be overcome with willpower, so it matters to know which factors identify teens at risk.

Our research question is: **which combination of social media use, sleep, stress, and anxiety identifies teens at risk of depression, and which daily behaviors could help lower that risk?**

### Why It Matters

Social media use, sleep, stress, and anxiety are often studied one at a time. If depression risk only appears when several factors occur together, models that look at one factor at a time will miss it. Knowing which *combination* matters, and which parts of it are changeable behaviors like sleep and social media use, could help schools, families, and clinicians decide which teens to check on and what to focus on.

### Our Approach

We treat depression risk as a binary classification problem, predicting a depression label (1 = depressed, 0 = not) from 13 features covering social media use, sleep, stress, anxiety, lifestyle, and demographics. We compare two kinds of models. **Linear models** (logistic regression, LDA, and Lasso) estimate how each factor relates to depression on its own and draw a single linear boundary. **Tree-based models** (a decision tree, bagging, a random forest, and boosting) split on one feature at a time, so they can capture combinations of factors and cutoff effects.

We expected the linear models to identify the important individual predictors and the tree-based models to capture how those predictors combine. We fit QDA as a check but left it out of the comparison, since 31 depressed teens are too few to estimate its separate covariance matrix.

### How Our Approach Differs from Previous Work

Earlier studies mostly use regression. Kelly et al. (2018) used multivariate regression on data from nearly 11,000 14-year-olds in the UK Millennium Cohort Study and found that heavier social media use was linked to poor sleep, low self-esteem, poor body image, and online harassment, which in turn were linked to more depressive symptoms. More recent studies use machine learning. Gohari et al. (2024) used a random forest on 56,008 Canadian students and found anxiety and sleep among the top correlates of depression, and Mao et al. (2026) used machine learning to study how screen time and activity interests combine to affect depression risk.

Our approach differs in two ways. First, **we compare many models on the same data** instead of relying on one, so we can check whether methods with very different assumptions agree on the same factors. Second, **we evaluate for a rare outcome.** With only 2.6% of teens depressed, a model that predicts “not depressed” for everyone is 97.4% accurate, so we use AUC and count how many depressed teens each model catches at two cutoffs.

### Key Components, Results, and Limitations

The project has four parts: data cleaning and encoding, exploratory data analysis, linear models, and tree-based models, all evaluated with the same cross-validation. The main result is that every model identifies the same four factors (sleep, social media use, stress, and anxiety), and in this dataset depression appears only when all four are present together. Tree-based models capture this pattern best.

The main limitations are the small number of depressed teens (31), observational and self-reported data that support associations rather than causal claims, a sample of only Instagram and TikTok users, and a depression label that follows a much cleaner pattern than real data, so performance would likely be lower on real teens.

## Setup

### Dataset

We use the *Teen Mental Health Dataset* from Kaggle, which contains survey responses from 1,200 teenagers aged 13–19 who use Instagram, TikTok, or both. Each teen has 12 predictors and a binary outcome, depression_label.

| Type | Variables |
|---|---|
| Hours | Daily social media use, screen time before bed, sleep, physical activity |
| 1–10 scales | Stress, anxiety, social media addiction |
| Categorical | Gender, platform, social interaction level (low, medium, high) |
| Other numeric | Age (13–19), GPA (2.0–4.0) |
| Outcome | Depression (0 or 1) |

The data has no missing values or duplicate rows, every value falls within its expected range, and the category labels are consistent, so no rows were removed.

**Only 31 of the 1,200 teens (2.6%) are labeled depressed.** The three categorical predictors are evenly split. Gender is 615 male and 585 female; platform is Instagram 411, TikTok 398, and both 391; and social interaction level is low 415, medium 416, and high 369.

![Categorical predictors](figures/12_categorical_predictors.png)

![Class balance](figures/01_class_balance.png)

### Exploratory Data Analysis

Only four features correlate with depression, and only weakly: sleep (−0.19), social media hours (0.18), stress (0.17), and anxiety (0.17). The other nine are near zero (|r| < 0.03).

![Correlation with depression](figures/02_correlation_with_depression.png)

No depressed teen has stress or anxiety below 7, sleeps 6 or more hours, or uses social media less than about 5 hours a day. Risk switches on past a cutoff instead of rising gradually.

![Depression rate by factor](figures/03_depression_rate_by_factor.png)

Among the 186 teens with high stress and high anxiety, every depressed teen has both short sleep and heavy social media use.

![High-risk scatter](figures/04_high_risk_scatter.png)

### Experimental Setup

**Encoding.** Gender is encoded as a 0/1 indicator (male), social interaction level as an ordered variable (low = 0, medium = 1, high = 2), and platform as two indicators (Instagram and TikTok, with “both” as the baseline). This gives 13 model features.

**Models and parameters.**

| Model | Parameters |
|---|---|
| Logistic regression | No penalty |
| LDA | Default priors (97.4% / 2.6%) and equal priors (50% / 50%) |
| Lasso | L1-penalized logistic regression; penalty chosen by cross-validation from 50 values (lambda from 0.1 to 1,000) |
| Decision tree | Gini splits; cost-complexity pruning level alpha chosen by cross-validation |
| Bagging | 500 trees, all 13 features considered at each split |
| Random forest | 500 trees; features per split (m) chosen by cross-validation from 1 to 13 |
| Boosting | 50 to 1,000 trees, learning rate 0.001 to 0.1, depth 1 to 3, chosen by cross-validated deviance |

**Evaluation.** Every model uses the same 5-fold stratified cross-validation (random_state = 0), which keeps about 6 depressed teens in each fold. Each teen’s predicted probability comes from a model trained on the other four folds, and any tuning is repeated inside each fold, so all results are out of sample. We report the cross-validated AUC, which measures how well a model ranks depressed teens above non-depressed teens, and the number of depressed teens caught and false alarms at a 0.5 cutoff (the default) and a 0.2 cutoff.

**Computing environment.** All experiments run in Google Colab on a CPU runtime, using pandas and numpy for data handling, scikit-learn for modeling and cross-validation, statsmodels for the logistic regression summary, and matplotlib for figures.

### Problem Setup

Logistic regression predicts the log-odds of depression as a weighted sum of the features. Lasso is the same model with a penalty that shrinks the weights of unhelpful features to zero. LDA assumes the features are normally distributed within each class with a shared covariance matrix, and uses Bayes’ rule to decide which class a teen most likely belongs to.

A decision tree splits the data on one feature at a time and predicts the majority class in each final leaf. Bagging averages 500 trees, each grown on a bootstrap sample. A random forest does the same but limits each split to a random subset of features, which makes the trees less alike. Boosting grows small trees one at a time, each fit to the errors of the model so far, and adds a shrunken version of each tree to the model.

The linear models use standardized features, so their coefficients are comparable across features. The tree-based models use the original values, since scaling doesn’t affect where trees split.

## Results

### Main Results

| Model | CV AUC | Caught (0.5) | False alarms (0.5) | Caught (0.2) | False alarms (0.2) |
|---|---|---|---|---|---|
| Logistic regression | 0.984 | 20 of 31 | 9 | 22 of 31 | 18 |
| LDA | 0.982 | 4 of 31 | 0 | 18 of 31 | 10 |
| Lasso | 0.980 | 6 of 31 | 0 | 20 of 31 | 10 |
| Decision tree | 0.918 | 26 of 31 | 3 | 26 of 31 | 3 |
| Bagging | 0.998 | 22 of 31 | 0 | 29 of 31 | 1 |
| Random forest | 0.9996 | 21 of 31 | 0 | 30 of 31 | 1 |
| **Boosting** | **0.995** | **29 of 31** | **0** | **29 of 31** | **0** |

#### Every model relies on the same four factors

Logistic regression finds sleep, anxiety, stress, and social media hours as the only predictors with p < 0.001. Lasso keeps exactly these four and shrinks the other nine to zero. They make up 74% of the random forest’s feature importance and nearly all of boosting’s. The models make very different assumptions, so this agreement means the finding doesn’t depend on any one method.

#### Depression requires all four factors together

The decision tree recovers the pattern as a four-split rule: stress above 6.5, sleep at or below 5.85 hours, anxiety above 6.5, and social media above 4.9 hours a day. One leaf holds all 31 depressed teens and no one else. A tree limited to three levels runs out of splits before reaching social media and never predicts depression.

![Decision tree](figures/06_pruned_tree.png)

#### Sleep is protective, and the other three factors raise risk

In Lasso, each additional standard deviation of sleep cuts the odds of depression by about 61% (odds ratio 0.39), while each additional standard deviation of social media use, stress, or anxiety roughly doubles the odds (odds ratios of about 2.1 to 2.2).

#### Tree-based models perform best

Boosting catches the most depressed teens at the default cutoff (29 of 31, with no false alarms). The random forest gives the best ranking (CV AUC 0.9996) and catches 30 of 31 at the 0.2 cutoff with one false alarm. Logistic regression, LDA, and Lasso also reach CV AUCs of about 0.98 but catch only 4 to 20 of 31 depressed teens at 0.5, because Lasso’s penalty and LDA’s default prior both pull predicted probabilities toward the 2.6% base rate.

![Random forest feature importance](figures/07_rf_feature_importance.png)

### Supplementary Results

**Cross-validation.** We used 5-fold stratified cross-validation because only 31 teens are depressed, and without stratification a fold could contain very few of them. We tuned on AUC instead of accuracy, since accuracy is 97.4% even for a model that never predicts depression.

**Lasso.** Cross-validation chose C = 0.133 (lambda = 7.5). The cross-validated AUC jumps to about 0.98 once the four key features enter and stays flat as the penalty weakens, so the other nine features add nothing.

**LDA priors.** Default priors catch only 4 of 31 depressed teens at 0.5. Equal priors catch 30 of 31 but falsely flag 143 non-depressed teens, which shows how much the prior drives LDA’s predictions when the outcome is rare.

**Decision tree.** Cross-validation chose alpha = 0 (no pruning), because the full tree already has only 5 leaves.

**Random forest.** The cross-validated AUC was highest at m = 4 features per split, slightly above bagging at m = 13. Considering fewer features per split makes the trees less alike, so averaging them reduces variance more.

| Features per split (m) | 1 | 2 | 3 | **4** | 6 | 9 | 13 (bagging) |
|---|---|---|---|---|---|---|---|
| CV AUC | 0.9903 | 0.9973 | 0.9993 | **0.9998** | 0.9997 | 0.9990 | 0.9987 |

**Boosting.** With a learning rate of 0.1, the held-out deviance was lowest at 277 trees (0.0106) and then rose to 0.0262 by 1,000 trees, while the AUC stayed near 0.994. Because AUC didn’t reveal this overfitting, we tuned boosting by deviance. With a learning rate of 0.001, deviance was still falling at 1,000 trees. The grid search chose a learning rate of 0.01, depth 2, and 1,000 trees (CV deviance 0.0107). We also tried AdaBoost, which did worse (CV AUC 0.965, 24 of 31 caught at 0.5).

![Boosting deviance by number of trees](figures/08_boosting_deviance_by_trees.png)

**Cutoffs.** The 0.2 cutoff is a fixed illustration, not a tuned value. We used it for every model to show what happens when moving away from the default 0.5, which rarely suits an outcome with 2.6% prevalence.

## Discussion

**Why tree-based models win.** Depression in this dataset appears only when all four cutoffs are crossed at once. A tree can express “high stress *and* short sleep *and* high anxiety *and* heavy social media use” directly through its splits, while logistic regression and LDA draw a single linear boundary, which can approximate that region but not match it. That’s why the linear models rank teens well (AUC about 0.98) but need a lower cutoff to catch them.

**Why the single tree has the lowest AUC.** A single tree gives every teen in a leaf the same probability, so its predictions are essentially 0 or 1. When a fold’s tree misses a depressed teen, that teen gets a probability of 0, tied with the non-depressed teens, and the ranking can’t recover. Bagging and the random forest average 500 trees, so their probabilities are smoother and their ranking is better, even though they catch fewer teens at 0.5.

**Comparison with existing approaches.** Our results are much better than studies on real data. Gohari et al. (2024) report an AUROC of 0.79 for a random forest on Canadian students, and Liu et al. (2025) report AUCs of about 0.84 to 0.88. Our near-perfect results come from the dataset itself: the depression label follows the same four-cutoff rule for every teen, with no exceptions, which real depression never does. So our results show that the models can recover a combination-of-factors pattern, but the specific scores wouldn’t carry over to real teens. The direction of our findings does match the literature, since Kelly et al. (2018) and Gohari et al. (2024) also link sleep, anxiety, and social media use to adolescent depression.

**Limitations.** With 31 depressed teens (about 6 per fold), catching one more or one fewer changes recall by about 3 percentage points, and the differences between boosting, bagging, and the random forest are only one or two teens. The data are observational and self-reported, so we can show which behaviors go with lower risk, not that changing them would lower it. The sample includes only Instagram and TikTok users aged 13–19, so the findings may not apply to other teens or platforms.

## Conclusion

We compared seven models, from logistic regression to boosting, for identifying teens at risk of depression from 13 features. Every model identified the same four factors: sleep, anxiety, stress, and social media use. In this dataset, depression appears only when a teen has high stress, high anxiety, short sleep, and heavy social media use all at once, a pattern the decision tree states directly as a rule. Sleep and social media use are the changeable factors: high-stress, high-anxiety teens with enough sleep or lighter social media use were not depressed. Tree-based models performed best, with boosting catching 29 of 31 depressed teens at the default cutoff with no false alarms.

As next steps, we would use a larger sample with more depressed teens, add factors such as home life, school connectedness, and cyberbullying, test the approach on real survey data, and include teens who use other platforms, such as X, Snapchat, or YouTube.

## References

1. Centers for Disease Control and Prevention (2026). *Youth Health in Focus: Findings From the National Youth Risk Behavior Survey 2015–2025.* U.S. Department of Health and Human Services. https://www.cdc.gov/yrbs/youth-health-in-focus/
2. Gohari, M.R., Doggett, A., Patte, K.A., Ferro, M.A., Dubin, J.A., Hilario, C., and Leatherdale, S.T. (2024). Using random forest to identify correlates of depression symptoms among adolescents. *Social Psychiatry and Psychiatric Epidemiology* 59(11), 2063–2071. https://doi.org/10.1007/s00127-024-02695-1
3. Hall, J.A., and Liu, D. (2022). Social media use, social displacement, and well-being. *Current Opinion in Psychology* 46, 101339. https://doi.org/10.1016/j.copsyc.2022.101339
4. James, G., Witten, D., Hastie, T., Tibshirani, R., and Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python.* Springer. https://www.statlearning.com
5. Kelly, Y., Zilanawala, A., Booker, C., and Sacker, A. (2018). Social Media Use and Adolescent Mental Health: Findings From the UK Millennium Cohort Study. *eClinicalMedicine* 6, 59–68. https://doi.org/10.1016/j.eclinm.2018.12.005
6. Liu, X., Cang, R., Zhang, Z., Li, P., Wu, H., Liu, W., and Li, S. (2025). Identification of depressive symptoms in adolescents using machine learning combining childhood and adolescence features. *BMC Public Health.* https://doi.org/10.1186/s12889-025-21506-z
7. Mao, L., He, R., Zhang, S., Ge, Y., Xu, E., Chen, Y., Cong, G., Miao, H., Jiang, Y., and Zhu, H. (2026). Impact of the Interaction Between Screen Time and Activity Interests on Adolescent Depression Risk: Construction of a Predictive Model Based on Machine Learning. *Actas Españolas de Psiquiatría* 54, 500–515. https://doi.org/10.62641/aep.v54i2.2068
8. Substance Abuse and Mental Health Services Administration (2025). *Key Substance Use and Mental Health Indicators in the United States: Results from the 2024 National Survey on Drug Use and Health.* https://www.samhsa.gov/data/
9. sunil123kumar (n.d.). Social Media Impact on Mental Health [Dataset]. Kaggle. https://www.kaggle.com/datasets/sunil123kumar/social-media-impact-on-mental-health
