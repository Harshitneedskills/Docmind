# bias_variance | Bias-Variance Tradeoff
Bias is the error introduced by approximating a complex real-world pattern with a simplified model. Variance is the error caused by sensitivity to the particular training sample. High-bias models underfit and miss structure, while high-variance models memorize noise. Total expected error decomposes into squared bias, variance, and irreducible noise. Increasing model capacity lowers bias but raises variance, so the best generalization sits at an intermediate complexity. Learning curves help diagnose which side you are on: a large gap between training and validation error signals variance.

# regularization | Regularization (L1 and L2)
Regularization adds a penalty on model weights to discourage overly complex fits. L2 regularization, also called ridge, penalizes the squared magnitude of weights and shrinks them smoothly toward zero. L1 regularization, called lasso, penalizes absolute values and drives some coefficients exactly to zero, which performs feature selection. Elastic net mixes both penalties. The strength of the penalty is a hyperparameter, usually tuned with cross-validation. Stronger regularization increases bias and reduces variance.

# gradient_descent | Gradient Descent
Gradient descent minimizes a loss function by repeatedly stepping opposite to its gradient. The learning rate controls step size: too large and the loss diverges, too small and training crawls. Stochastic gradient descent estimates the gradient from a single example, and mini-batch gradient descent uses a small batch, trading noise for speed. Momentum accumulates past gradients to smooth oscillations. Adam adapts a per-parameter learning rate using running estimates of the first and second moments of the gradient.

# cross_validation | Cross-Validation
Cross-validation estimates how well a model generalizes by rotating which portion of the data is held out. In k-fold cross-validation the data is split into k folds, the model trains on k-1 folds and validates on the remaining one, and the scores are averaged. Stratified folds preserve class proportions, which matters for imbalanced labels. For time series, use forward-chaining splits so the model never trains on the future. Cross-validation is also the standard way to select hyperparameters without touching the final test set.

# random_forest | Random Forests
A random forest is an ensemble of decision trees trained on bootstrap samples of the data. At each split only a random subset of features is considered, which decorrelates the trees. Predictions are averaged for regression or voted for classification, which sharply reduces variance compared with a single deep tree. Out-of-bag samples, the rows left out of each bootstrap, give a free validation estimate. Forests handle mixed feature types and need little scaling, though they can be slow to predict with many trees.

# gradient_boosting | Gradient Boosting
Gradient boosting builds trees sequentially, where each new tree fits the residual errors, more precisely the negative gradient of the loss, of the ensemble so far. A small learning rate called shrinkage and shallow trees keep each step weak, and many steps add up to a strong model. Libraries such as XGBoost and LightGBM add regularization, histogram-based splits, and fast training. Boosting reduces bias and often beats random forests on tabular data, but it is more prone to overfitting if run for too many rounds, so early stopping is common.

# pca | Principal Component Analysis
Principal component analysis finds orthogonal directions of maximum variance in the data. The components are the eigenvectors of the covariance matrix, and each eigenvalue gives the variance captured along its direction. Projecting onto the top components reduces dimensionality while keeping most of the information. Features should be standardized first, otherwise large-scale variables dominate. The explained variance ratio guides how many components to keep. PCA is linear and unsupervised, so it ignores labels.

# kmeans | K-Means Clustering
K-means partitions data into k clusters by alternating two steps: assign each point to its nearest centroid, then recompute each centroid as the mean of its points. It converges to a local optimum, so results depend on initialization, and k-means++ seeding improves this. The objective is the within-cluster sum of squares. The elbow method and the silhouette score help choose k. K-means assumes roughly spherical clusters of similar size and is sensitive to outliers and feature scale.

# logistic_regression | Logistic Regression
Logistic regression models the probability of a binary outcome by passing a linear combination of features through the sigmoid function. It is trained by minimizing log loss, also called cross-entropy, with gradient-based optimization. Coefficients are interpretable as changes in log-odds per unit of a feature. The decision threshold defaults to 0.5 but can be moved to trade off false positives against false negatives. Multiclass problems use softmax regression. Regularization is routinely applied to avoid overfitting.

# precision_recall | Precision, Recall and F1
Precision is the fraction of predicted positives that are truly positive, and recall is the fraction of actual positives that the model finds. Raising the decision threshold typically increases precision and lowers recall. The F1 score is the harmonic mean of the two and punishes imbalance between them. Accuracy can be misleading when classes are skewed, so precision-recall curves and average precision are preferred in that setting. ROC-AUC measures ranking quality across all thresholds.

# class_imbalance | Handling Class Imbalance
When one class is rare, as in fraud or intrusion detection, a model can achieve high accuracy by always predicting the majority. Remedies include class weights that penalize minority errors more, oversampling the minority class, undersampling the majority, and synthetic oversampling such as SMOTE. Resampling must be applied only inside the training folds to avoid leakage. Evaluate with precision, recall, and PR-AUC rather than accuracy, and consider tuning the decision threshold for the business cost of each error.

# hypothesis_testing | Hypothesis Testing and p-values
A hypothesis test asks whether observed data is surprising under a null hypothesis. The p-value is the probability of seeing a result at least as extreme as the one observed if the null is true; it is not the probability that the null is true. A small p-value below the chosen significance level, often 0.05, leads to rejecting the null. Type I error is a false positive and type II error is a false negative; statistical power is one minus the type II rate. Running many tests inflates false positives, so apply a correction such as Bonferroni.

# data_leakage | Data Leakage
Data leakage happens when information unavailable at prediction time sneaks into training, producing inflated validation scores that collapse in production. Common causes are fitting scalers or imputers on the full dataset before splitting, including a feature derived from the target, duplicate rows across train and test, and random splits on time-ordered data. Wrapping preprocessing and the model in a single pipeline that is fit only on training folds prevents most leakage. Suspiciously perfect scores are a red flag.

# transformers_attention | Transformers and Self-Attention
The transformer replaces recurrence with self-attention, letting every token weigh every other token in the sequence. Each token is projected into a query, key, and value vector; attention weights come from the softmax of scaled dot products between queries and keys, and the output is a weighted sum of values. Multi-head attention runs several such projections in parallel to capture different relations. Positional encodings inject word order, and layers are stacked with residual connections and layer normalization. Attention cost grows quadratically with sequence length.

# word_embeddings | Word Embeddings
Word embeddings map words to dense vectors so that words used in similar contexts lie close together. Word2vec learns them by predicting a word from its neighbors or the reverse, and GloVe factorizes global co-occurrence statistics. Cosine similarity between vectors measures semantic closeness, and analogies such as king minus man plus woman land near queen. Static embeddings give one vector per word, whereas contextual models produce a different vector depending on the surrounding sentence.

# rag_overview | Retrieval-Augmented Generation
Retrieval-augmented generation grounds a language model in external documents. A retriever first fetches passages relevant to the question, and the generator then writes an answer conditioned on them, ideally with citations. This reduces hallucination and lets knowledge be updated without retraining. Hybrid retrieval combines keyword search such as BM25 with dense semantic search, often merged using reciprocal rank fusion. Quality is measured separately for retrieval, using recall and MRR, and for generation, using faithfulness to the retrieved context.

# dropout_nn | Dropout and Overfitting in Neural Networks
Dropout randomly zeroes a fraction of neuron activations during training, which prevents units from co-adapting and acts like averaging many thinner networks. At inference all units are active and activations are scaled accordingly. Other defenses against overfitting in deep networks include weight decay, data augmentation, batch normalization, and early stopping on a validation set. Large networks trained on small datasets overfit quickly, so monitoring the gap between training and validation loss is essential.

# model_drift | Model Monitoring and Drift
Deployed models degrade when the world changes. Data drift means the input feature distribution shifts, while concept drift means the relationship between features and the target changes. Drift can be detected by comparing live and training distributions with the population stability index or the Kolmogorov-Smirnov test. Monitoring should also track prediction distributions, latency, and, when labels arrive late, delayed accuracy. A sustained alert should trigger investigation and retraining on fresh data.
