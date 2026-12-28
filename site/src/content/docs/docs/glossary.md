---
title: Glossary
description: Every model and technique the project mentions, in a few lines each.
sidebar:
  badge:
    text: Done
    variant: success
---

Each entry says what the thing is, what problem it solves and what it costs. Some of these are alternatives we considered and didn't choose.

## Recommender fundamentals

### Collaborative filtering (CF)

Learns from the user × item interaction matrix alone ("people who read X also read Y").

- **Solves:** captures taste signals that are invisible in metadata (quality, tone, cross-genre affinities).
- **Trade-offs:** can't handle new items or users (cold start); drifts toward popular items; struggles with sparsity (~0.01% density here).
- **Libraries:** `implicit`, `RecBole`.
- **References:** [Hu et al. 2008](/docs/references/).

### Content-based filtering

Represents items by their features and recommends items similar to a user's history.

- **Solves:** cold start for new items; explainability.
- **Trade-offs:** over-specialization (filter bubbles); no sense of quality, since two similar blurbs can get very different reader reactions.
- **Libraries:** `sentence-transformers`, `scikit-learn`.

### Hybrid recommender

Combines CF and content signals: by blending scores, switching between them, or (as here) in one model whose vectors are built from both.

- **Solves:** each family covers the other's weaknesses.
- **Trade-offs:** more moving parts; you need ablations to show both signals actually contribute.

### Implicit feedback

Signals of consumption (read, shelved, clicked) rather than explicit ratings.

- **Solves:** far denser than ratings.
- **Trade-offs:** missing ≠ negative; positives are noisy.

### Cold start

The problem of recommending for users or items with little or no history.

- **Addressed here by:** content features in the book tower, ID dropout, and a history-based (not ID-based) user tower.

### Popularity bias

The tendency of models trained on interaction data to over-recommend popular items.

- **Addressed here by:** logQ correction (training), MMR and caps (re-ranking).

## Classical retrieval models

### Popularity baseline

Recommends the most-consumed items (globally or recently).

- **Solves:** provides the non-personalized floor.
- **Trade-offs:** identical for everyone.

### Item-kNN / co-occurrence

Item–item similarity computed from co-consumption (e.g. cosine over item columns).

- **Solves:** strong, simple CF; easy to explain.
- **Trade-offs:** no cold-start ability; the similarity matrix gets large.
- **Libraries:** `implicit` (`CosineRecommender`), NumPy/SciPy.

### Matrix factorization / implicit ALS

Factorizes the interaction matrix as R ≈ U·Vᵀ, with confidence weights for implicit data, solved by alternating least squares.

- **Solves:** scalable, strong pure-CF baseline.
- **Trade-offs:** no side features; new users or items need fold-in.
- **Libraries:** `implicit`.
- **References:** [Hu et al. 2008](/docs/references/).

### BPR (Bayesian Personalized Ranking)

A pairwise loss: score a user's consumed item above a sampled unconsumed one.

- **Solves:** optimizes ranking directly for implicit data.
- **Trade-offs:** one negative at a time → slow convergence; usually weaker than softmax losses.
- **Libraries:** `implicit`, `RecBole`.
- **References:** [Rendle et al. 2009](/docs/references/).

### EASE

A linear item–item autoencoder with a closed-form solution (one matrix inverse).

- **Solves:** a surprisingly strong baseline, often competitive with deep models.
- **Trade-offs:** needs an items × items dense inverse, so it's only feasible up to ~50–100K items.
- **Libraries:** NumPy, `RecBole`.
- **References:** [Steck 2019](/docs/references/).

### LightFM

A hybrid matrix factorization where user and item vectors are sums of feature embeddings.

- **Solves:** cold start with side features; essentially a shallow two-tower model.
- **Trade-offs:** linear feature fusion; maintenance of the library has stalled.
- **Libraries:** `lightfm`.
- **References:** [Kula 2015](/docs/references/).

## Deep-learning building blocks

### Embedding / EmbeddingBag

A learnable lookup table mapping IDs to dense vectors. `EmbeddingBag` looks up several IDs (e.g. a book's tags) and averages or sums them in one operation.

- **Solves:** handles high-cardinality categoricals compactly; similar items end up with similar vectors.
- **Trade-offs:** memory grows with vocabulary × dimension; rare IDs get poorly trained vectors.
- **Libraries:** `torch.nn.Embedding`, `torch.nn.EmbeddingBag`.

### MLP (multi-layer perceptron)

Linear layers alternating with non-linear activations.

- **Solves:** learns non-linear feature interactions.
- **Trade-offs:** depth gives diminishing returns in two-tower models; more parameters means more risk of overfitting.
- **Libraries:** `torch.nn.Sequential`, `torch.nn.Linear`.

### Activation functions (ReLU, GELU)

Element-wise non-linearities between layers. ReLU = max(0, x); GELU is a smooth variant used in transformers.

- **Solves:** without them, stacked linear layers collapse into one linear layer.
- **Trade-offs:** ReLU can produce "dead" units; GELU costs slightly more.

### Normalization layers (LayerNorm, BatchNorm)

Re-center and re-scale activations. LayerNorm works per example, BatchNorm per batch.

- **Solves:** stabilizes and speeds up training.
- **Trade-offs:** BatchNorm behaves differently at training and inference time and interacts badly with in-batch losses. **Prefer LayerNorm in towers.**
- **References:** [Ba et al. 2016](/docs/references/).

### Dropout

Randomly zeroes a fraction of activations during training.

- **Solves:** regularization, much like feature bagging.
- **Trade-offs:** slows convergence; switch it off at inference (`model.eval()`).

### Residual connections

Add a layer's input to its output (x + f(x)).

- **Solves:** lets deeper networks train stably.
- **References:** [He et al. 2016](/docs/references/).

### L2 normalization

Scale vectors to unit length so the dot product equals cosine similarity.

- **Solves:** prevents vector-norm inflation (popularity dominance); bounded, stable scores; clean nearest-neighbor search.
- **Trade-offs:** throws away the magnitude, which can carry useful popularity information. Needs a temperature.

### Temperature (τ)

Divides scores before the softmax; a smaller τ means a sharper distribution.

- **Solves:** turns bounded cosine scores into usefully sharp probabilities.
- **Trade-offs:** too small is unstable, too large learns slowly. Make it learnable.

### AdamW

An adaptive per-parameter learning-rate optimizer with weight decay correctly decoupled from the gradient update.

- **Solves:** robust default for neural networks; little tuning needed.
- **Trade-offs:** memory for two moment estimates per parameter.
- **References:** [Kingma & Ba 2015; Loshchilov & Hutter 2019](/docs/references/).

### Learning-rate warmup + cosine decay

Ramp the learning rate up over the first steps, then decay it smoothly.

- **Solves:** avoids early instability; ends training with fine adjustments.

### Mixed precision (bf16)

Computes in 16-bit floats while keeping critical values in 32-bit.

- **Solves:** roughly halves GPU memory and speeds up training.
- **Trade-offs:** rare numerical issues; needs Ampere-generation GPUs or newer (A10, L4, A100, H100).
- **Libraries:** `torch.autocast`.

### Early stopping

Stop when a validation metric stops improving, the same idea as in GBDTs.

- **Solves:** prevents overfitting; saves compute.

## Two-tower models and retrieval learning

### Two-tower model (dual encoder, DSSM)

Two networks map users and items into the same vector space; relevance = dot product. The towers only interact at the very end ("late interaction").

- **Solves:** item vectors can be precomputed and indexed, so retrieval over millions of items takes milliseconds; content features give cold-start ability.
- **Trade-offs:** can't model user × item feature crosses (that's the ranker's job).
- **Libraries:** PyTorch, `torch-rechub`, TensorFlow Recommenders.
- **References:** [Huang et al. 2013; Covington et al. 2016; Yi et al. 2019](/docs/references/).

### Sentence-transformers

Transformer models fine-tuned so that a sentence's embedding captures its meaning (cosine similarity ≈ semantic similarity).

- **Solves:** turns descriptions into strong features without training anything yourself.
- **Trade-offs:** generic, not tuned to reader taste; English-centric unless you use a multilingual model.
- **Libraries:** `sentence-transformers`.
- **References:** [Reimers & Gurevych 2019; Wang et al. 2020](/docs/references/).

### Contrastive loss / InfoNCE

Pull matching pairs together and push non-matching pairs apart, via a softmax over one positive and many negatives.

- **Solves:** learns an embedding space directly from co-occurrence pairs.
- **Trade-offs:** quality depends on the number and quality of negatives.
- **References:** [van den Oord et al. 2018](/docs/references/).

### Sampled softmax

Approximates the softmax over the full catalog by using a sample of items in the denominator.

- **Solves:** a full softmax over millions of items per step is infeasible.
- **Trade-offs:** biased unless corrected for how negatives are sampled (→ logQ).
- **References:** [Bengio & Senécal 2008; Jean et al. 2015](/docs/references/).

### In-batch negatives

Uses the other examples' targets in the same batch as negatives.

- **Solves:** free negatives, since their vectors are already computed.
- **Trade-offs:** negatives are drawn in proportion to popularity (biased); possible false negatives (two users in the batch reading the same book; mask these).
- **References:** [Hidasi et al. 2016; Yi et al. 2019](/docs/references/).

### logQ correction

Subtract log Q(i), the item's sampling probability, from its logit during training.

- **Solves:** corrects the popularity bias of in-batch sampling toward the full-softmax objective.
- **Trade-offs:** needs the real probability of sampling each item, which is not the same as its read count when targets per user are capped; training only, never at inference.
- **References:** [Yi et al. 2019; Bengio & Senécal 2008](/docs/references/).

### Mixed negative sampling

Combines in-batch negatives with uniformly sampled catalog items.

- **Solves:** in-batch negatives rarely include long-tail items.
- **Trade-offs:** extra item-tower forward passes.
- **References:** [Yang et al. 2020](/docs/references/).

### Hard-negative mining

Uses items the current model scores highly but the user didn't consume.

- **Solves:** sharpens fine distinctions.
- **Trade-offs:** high false-negative risk; can destabilize training. Add it late, at a low proportion.

### Cross-batch memory / momentum queue

Reuses item vectors from recent batches as extra negatives.

- **Solves:** many more negatives without a bigger batch.
- **Trade-offs:** stale vectors; still needs logQ.
- **References:** [He et al. 2020](/docs/references/).

### Debiased contrastive loss

Corrects the contrastive objective for the probability that a sampled negative is actually a positive.

- **Solves:** false negatives.
- **Trade-offs:** needs an estimate of the positive rate.
- **References:** [Chuang et al. 2020](/docs/references/).

### Word2vec-style smoothed sampling

Sample negatives ∝ popularity^0.75.

- **Solves:** sits between uniform and popularity sampling.
- **Trade-offs:** still needs its own logQ correction.
- **References:** [Mikolov et al. 2013](/docs/references/).

### ID dropout (DropoutNet)

During training, randomly replace an item's ID embedding with an "unknown" vector.

- **Solves:** forces content features to carry signal on their own → good vectors for new or rare items.
- **Trade-offs:** slightly lower accuracy on popular items if p is too high; make p depend on item frequency.
- **References:** [Volkovs et al. 2017](/docs/references/).

### History truncation augmentation

Randomly shorten user histories during training.

- **Solves:** matches the training distribution to short serving profiles (5–7 books).
- **Trade-offs:** slightly less signal per example for heavy users.

### SASRec

A causal transformer over a user's item sequence; the output at the last position predicts the next item.

- **Solves:** models order, recency and complex sequential patterns; an upgrade to the user tower.
- **Trade-offs:** more compute and tuning; gains depend on how sequential the domain is.
- **Libraries:** `RecBole`, plain PyTorch.
- **References:** [Kang & McAuley 2018; Vaswani et al. 2017](/docs/references/).

### BERT4Rec

A bidirectional transformer trained by masking items in the middle of the sequence.

- **Solves:** uses context on both sides during training.
- **Trade-offs:** the training task doesn't match next-item prediction; replication studies found a properly trained SASRec matches or beats it.
- **Libraries:** `RecBole`.
- **References:** [Sun et al. 2019; Petrov & Macdonald 2022](/docs/references/).

### Multi-interest models (MIND, ComiRec)

Represent a user with K vectors; score = max over interests.

- **Solves:** readers with several distinct tastes get averaged into a vector that matches none of them well.
- **Trade-offs:** K× retrieval cost; picking K; harder to train.
- **Libraries:** `torch-rechub`, `RecBole`.
- **References:** [Li et al. 2019; Cen et al. 2020](/docs/references/).

### NCF (neural collaborative filtering)

Replaces the dot product with an MLP over the [user, item] vectors.

- **Solves:** in theory, more expressive matching.
- **Trade-offs:** breaks fast nearest-neighbor retrieval; a well-tuned dot product beats it in practice.
- **References:** [He et al. 2017; Rendle et al. 2020](/docs/references/).

## Nearest-neighbor search

### FAISS (Flat, IVF, PQ)

A library for vector similarity search. *Flat* = exact brute force; *IVF* = cluster first, then search a few clusters; *PQ* = compressed vectors.

- **Solves:** fast top-k by inner product or cosine.
- **Trade-offs:** approximate indexes trade recall for speed and memory. Exact search is enough at ≤ 1M items.
- **Libraries:** `faiss-cpu`.
- **References:** [Johnson et al. 2019](/docs/references/).

### HNSW

A navigable graph index for approximate nearest neighbors.

- **Solves:** excellent recall/latency trade-off at large scale.
- **Trade-offs:** high memory; slow to build.
- **Libraries:** `hnswlib`, FAISS.
- **References:** [Malkov & Yashunin 2020](/docs/references/).

## Ranking models

### Logistic regression

A linear model on features.

- **Solves:** a transparent ranking baseline.
- **Trade-offs:** interactions must be hand-built.
- **Libraries:** `scikit-learn`.

### Factorization Machines (FM)

Linear model + pairwise feature interactions through latent factors.

- **Solves:** learns crosses between sparse categorical features.
- **Trade-offs:** only 2nd-order interactions; weaker on dense numeric features.
- **Libraries:** `torch-rechub`, `fuxictr`.
- **References:** [Rendle 2010](/docs/references/).

### Gradient-boosted decision trees (XGBoost, LightGBM, CatBoost)

Additive ensembles of trees fitted to gradients.

- **Solves:** state of the art on tabular features; automatic interactions; native learning-to-rank objectives.
- **Trade-offs:** don't learn from raw sequences or embeddings as well as neural models do.
- **Libraries:** `xgboost`, `lightgbm`, `catboost`.
- **References:** [Chen & Guestrin 2016; Ke et al. 2017; Prokhorenkova et al. 2018; Grinsztajn et al. 2022](/docs/references/).

### Wide & Deep

A linear "wide" part (memorizes specific crosses) trained jointly with a "deep" MLP (generalizes through embeddings).

- **Solves:** balances memorization and generalization with sparse IDs.
- **Trade-offs:** the wide crosses are still hand-specified.
- **Libraries:** `torch-rechub`, `fuxictr`.
- **References:** [Cheng et al. 2016](/docs/references/).

### DeepFM

An FM component and a deep MLP that share embeddings.

- **Solves:** removes Wide & Deep's manual crosses (the FM learns 2nd-order crosses).
- **Trade-offs:** gains depend on having many sparse categorical fields.
- **Libraries:** `torch-rechub`, `fuxictr`.
- **References:** [Guo et al. 2017](/docs/references/).

### DCN-v2 (Deep & Cross Network v2)

Cross layers that learn explicit bounded-degree feature crosses, combined with an MLP.

- **Solves:** efficient higher-order crosses; a strong modern baseline.
- **Trade-offs:** more hyperparameters.
- **Libraries:** `fuxictr`, `torch-rechub`, plain PyTorch.
- **References:** [Wang et al. 2021](/docs/references/).

### DIN (Deep Interest Network)

Attention over the user's history, *weighted by relevance to the candidate item*.

- **Solves:** "target attention": only the relevant parts of the history matter for each candidate. This is exactly what the two-tower dot product can't do.
- **Trade-offs:** needs sequences at serving time; cost grows with history length × candidates.
- **Libraries:** `torch-rechub`, `fuxictr`.
- **References:** [Zhou et al. 2018](/docs/references/).

### BST (Behavior Sequence Transformer)

A transformer over [history items + candidate].

- **Solves:** models order and item–item interactions within the sequence.
- **Trade-offs:** the heaviest model here; needs a GPU and careful tuning.
- **Libraries:** `torch-rechub`.
- **References:** [Chen et al. 2019](/docs/references/).

### AutoInt / FT-Transformer

Self-attention across feature fields (each field becomes a token).

- **Solves:** learned feature interactions for tabular data.
- **Trade-offs:** rarely beats tuned GBDTs on medium-sized tabular data.
- **References:** [Song et al. 2019; Gorishniy et al. 2021](/docs/references/).

## Learning-to-rank objectives

### Pointwise

Predict each item's label independently (log loss / regression).

- **Solves:** simple, calibrated-ish scores.
- **Trade-offs:** optimizes a proxy, not the order.

### Pairwise (RankNet)

Learn that relevant items should score above irrelevant ones, pair by pair.

- **Solves:** optimizes relative order.
- **Trade-offs:** all pairs weighted equally, including swaps deep in the list that nobody sees.
- **References:** [Burges et al. 2005](/docs/references/).

### LambdaRank / LambdaMART

Pairwise gradients weighted by the change in NDCG if the pair were swapped; LambdaMART = LambdaRank + boosted trees.

- **Solves:** concentrates learning on the top of the list.
- **Trade-offs:** needs grouped data (one group per user).
- **Libraries:** `lightgbm` (`lambdarank`), `xgboost` (`rank:ndcg`).
- **References:** [Burges 2010](/docs/references/).

### Listwise softmax (ListNet-style)

Softmax over each user's candidate list; cross-entropy against the label distribution.

- **Solves:** a ranking objective that's easy to use with neural rankers.
- **Trade-offs:** sensitive to the label scale and candidate count.
- **References:** [Cao et al. 2007](/docs/references/).

## Evaluation

### Recall@k

Share of a user's future positives that appear in the top k.

- **Use:** retrieval quality and the ceiling for the ranker.

### NDCG@k

Discounted gain of graded relevance by position, normalized by the ideal ordering.

- **Use:** the main ranking metric.
- **References:** [Järvelin & Kekäläinen 2002](/docs/references/).

### MRR

Mean of 1 / (rank of the first relevant item).

- **Use:** "how far down is the first hit?"

### Coverage / novelty

Share of the catalog ever recommended; average popularity of recommended items.

- **Use:** detects popularity collapse.

### Sampled metrics (pitfall)

Ranking the positive among ~100 random negatives.

- **Problem:** can reverse model comparisons. Evaluate against the full catalog.
- **References:** [Krichene & Rendle 2020](/docs/references/).

### Paired bootstrap

Resample users with replacement and recompute the metric difference between two models.

- **Use:** confidence intervals for "model A beats model B".
- **References:** [Efron & Tibshirani 1993](/docs/references/).

## Post-processing and explainability

### MMR (Maximal Marginal Relevance)

Greedy selection balancing relevance against similarity to the items already chosen.

- **Solves:** diversity in the final list.
- **Trade-offs:** one parameter (λ); a slight NDCG cost.
- **References:** [Carbonell & Goldstein 1998](/docs/references/).

### SHAP

Shapley-value feature attributions (TreeSHAP is exact and fast for GBDTs).

- **Solves:** global and per-prediction explanations for the ranker.
- **Trade-offs:** explains the model, not causality; correlated features share credit.
- **Libraries:** `shap`.
- **References:** [Lundberg & Lee 2017](/docs/references/).

### Inference-time popularity penalty

`score − β · log(popularity)`.

- **Solves:** a product knob for how niche recommendations should be. A different thing from logQ, which corrects a *training* bias.
- **Trade-offs:** β is a judgment call; evaluate its effect on NDCG and coverage together.
