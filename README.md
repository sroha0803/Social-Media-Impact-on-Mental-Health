# Social-Media-Impact-on-Mental-Health


### Title: Predicting Teen Depression from Daily Behaviors

### Abstract (unfinished): 
We study whether combinations of social media use, sleep, stress and anxiety can identify teenagers at risk of depression. Using a kaggle dataset of 1200 teens aged 13-19, we compare multiple models such as LDA, QDA, lasso, and logistic regression with tree based models such as decision trees, random forest, and boosting. Because only 31 teens were depressed, we use CV and evaluate on AUC instead of accuracy. xxx perfomed best, and xxx predictors were the most consistent across models.

### Documentation:

### Introduction: 

In 2024, about 1 in 6 U.S. teens aged 12 to 17 (15.4%, or 3.8 million) had a major depressive episode. In 2025, 1 in 3 high school students still felt sad or hopeless almost every day for two weeks or more. As CDC Deputy Director Dr. Jennifer Shuford put it, “progress is possible when schools, families, and communities work together to support young people.” Teen depression isn't a weakness or something that can be overcome with willpower. That's why our team wants to look at factors such as social media use, sleep, and others together so we can spot teens at risk of depression earlier and help intervene.

To explore this problem, we turn depression risk into a binary classification problem, using 13 features including social media use, sleep, stress, anxiety, lifestyle and demographics. We compare interpretable models such as logistic regression, lasso, LDA, against tree-based models such as decision tree, bagging, and random forest. We expect linear models to identify individual predictors and use trees to capture combinations of predictors. We decided to omit QDA from our overall analysis due to small sample size, but tested it anyways in the code.

Earlier studies use regression. Kelly et al. (2019) used multivariate regression on data from almost 11000 14-year olds and found that heavier social media use was tied to poor sleep, low self-esteem, and online harassment, which in turn were tied to more depressive systems. More recent studies have used machine learning techniques such as random forests to find predictors of adolescent depression. Jiang et al. notes that most studies look at behaviors one at a time using only a few methods. Our approach differs by comparing interpretable and flexible models, so we can check whether different methods agree on the same factors. Furthermore, we also use AUC instead of accuracy to evaluate models, because we are working with a small sample size.

(Unfinished)
Our key components include data cleaning, exploratory data analysis, logistic regression, lda, lasso, tree-based models. The main result is that xxx. Our main limitation is that we only have few depressed teens. Other limitations include self-reported data, possibly synthetic data, and that we can only make associational claims using our results. The findings may not apply to teens using other platforms, as the sample only comes from Instagram and TikTok users.

### Setup: Set up the stage for your experimental results.

We are using the _Teen Mental Health Dataset_ from Kaggle, which contains survey responses from 1200 teenagers aged 13-19 who use Instagram, TikTok or both. Each teen has 12 predictors covering social media habits, lifestyle, academics and mental health, with the binary outcome depression_label. The data has no missing vales or duplicate rows, all values fall within their expected ranges, and the category labels are consistent, so we did not remove any rows. 

![Categorical predictors](figures/12_categorical_predictors.png)

Only 31 of the 1200 teens (2.6%) are labeled depressed. The three categorical predictors are evenly split. Gender is 615 male and 585 female. Platform is Instagram 411, TikTok 398 and both 391. Social interaction level is low 415, medium 416 and high 369. For modeling, we encoded gender as a 0/1 indicator (male), social interaction level as an ordered variable (low = 0, medium = 1, high = 2), and platform as two indicators (Instagram and TikTok, with "both" as the baseline). This gives 13 model features.

Describe the experimental setup, including what models you are going to run, what parameters you plan to use, and what computing environment you will execute on.
Describe the problem setup (e.g., for neural networks, describe the network that you are going to use in the experiments).

We are using several models to predict depression_label from the 13 encoded features. First, we use logistic regression and LDA as baseline classifiers. Next, we use lasso to add variable selection to logistic regression. Pruned decision tree, bagging, and random forest capture combinations of factors and nonlinear effects. 

Say something about how we evaluated models based on notebook

All experiments run in Google Colab on CPU runtime, using python packages such as pandas and numpy for data handling, scikit-learn for modeling and cross-validation, statsmodels for logistic regression summary, and matplotlib for figures.

Logistic regression predicts the log-odds of depression as a weighted sum of the features. Lasso is the same model with a penalty that shrinks the weights of unhelpful features to zero. LDA instead assumes the features follow a normal distribution within each class and uses Bayes' rule to decide which class a teen most likely belongs to. These three models use standardized features, so their coefficients are comparable across features. The tree-based models use the original values, since scaling doesn't affect where trees split.



### Results: Describe the results from your experiments.
Main results: Describe the main experimental results you have; this is where you highlight the most interesting findings.
Supplementary results: Describe the parameter choices you have made while running the experiments. Justify those choices.

### Discussion: Discuss the results obtained above. If your results are very good, compare them with existing approaches you can find online. If your results are not as good as you had hoped for, make a good-faith diagnosis about what the problem is.

### Conclusion: In several sentences, summarize what you have done in this project.

### References: 

1. Mao, L., He, R., Zhang, S., Ge, Y., Xu, E., Chen, Y., Cong, G., Miao, H., Jiang, Y., and Zhu, H. (2026). Impact of the Interaction Between Screen Time and Activity Interests on Adolescent Depression Risk: Construction of a Predictive Model Based on Machine Learning. Actas Españolas de Psiquiatría 54, 500–515. https://doi.org/10.62641/aep.v54i2.2068.
2. Kelly, Y., Zilanawala, A., Booker, C., and Sacker, A. (2018). Social Media Use and Adolescent Mental Health: Findings From the UK Millennium Cohort Study. eClinicalMedicine 6, 59–68. https://doi.org/10.1016/j.eclinm.2018.12.005.
3. Hall, J.A., and Liu, D. (2022). Social media use, social displacement, and well-being. Current Opinion in Psychology 46, 101339. https://doi.org/10.1016/j.copsyc.2022.101339.
4. Gohari, M.R., Doggett, A., Patte, K.A., Ferro, M.A., Dubin, J.A., Hilario, C., and Leatherdale, S.T. (2024). Using random forest to identify correlates of depression symptoms among adolescents. Soc Psychiatry Psychiatr Epidemiol 59, 2063–2071. https://doi.org/10.1007/s00127-024-02695-1.

