---
title: Ranking
description: Putting 200 candidates in the right order, and knowing when a complicated model isn't worth it.
sidebar:
  badge:
    text: Planned
    variant: note
---

We now have 200 books, and a visitor will look at perhaps ten. Most of the value is in the order, and with only 200 books to consider, we can afford to think about each of them.

## What a second look can see

Retrieval placed the reader and the book on a map separately. Ranking puts them side by side, and can ask questions about the pair:

- Is this the next book in a series the reader has started, and did they like the last one?
- Have they read this author before? How did they rate them?
- How much of what they read is in this genre?
- Is it far longer than anything they usually finish?

We expect the first question to be among the most useful, and it is precisely the one retrieval can't ask.

Two rules limit what we may ask. Every answer must use only what was known before the window starts, as on the [data page](/docs/data/). And every answer must also be possible for a visitor who names five to seven books without dates. "How many books do you read per month?" is a fine question for a member of Goodreads and an impossible one for a visitor, so it is out. We would rather drop a good feature than train a model on something it will never see again.

For the same reason, we will shorten the history of some readers here too. A ranker raised on long histories would not know what to do with a short one.

## Grading the past

To teach a model to order books, we need examples of a good order. We take readers from window B, ask the finished retrieval model for 200 candidates each, and see what they really did:

| What happened | Grade |
|---|---|
| Rated it 5 | 3 |
| Rated it 4 | 2 |
| Read it, with a lower rating or none | 1 |
| Nothing | 0 |

A plain yes or no would be simpler, but it would treat a beloved book and a tolerated one as equals.

Be careful with that zero. It doesn't mean the reader disliked the book. They may never have heard of it. We have no record of what anyone was shown, only of what they did. The grades are still useful for ordering, but we should never read a score as "the chance you'll like this".

Some readers will have no good book among their 200. There is nothing to learn from them, so they leave the training data. They stay in the evaluation, where they count as zero. Removing them there as well would be a comfortable way of hiding retrieval's failures.

## Why we expect trees to win

Our ranker will be [LightGBM](/docs/glossary/#gradient-boosted-decision-trees-xgboost-lightgbm-catboost), an ensemble of decision trees. That may sound old-fashioned next to a neural network. But the inputs here are a modest number of well-defined columns, and on tables of that kind, trees are still remarkably hard to beat ([Grinsztajn et al. 2022](/docs/references/)). They train without a graphics card, and we can ask them [why they decided what they did](/docs/glossary/#shap).

We will train it with [LambdaRank](/docs/glossary/#lambdarank--lambdamart), which cares about order instead of exact scores, and cares most about the top. Swapping the first and second book matters. Swapping number 150 and number 151 doesn't, because nobody will ever see them.

## Giving the neural networks a fair chance

An expectation isn't evidence, so later we will test it. Eight approaches will compete, from simply keeping retrieval's order, through [logistic regression](/docs/glossary/#logistic-regression) and two tree models, to four neural networks. Two of those, [DIN](/docs/glossary/#din-deep-interest-network) and [BST](/docs/glossary/#bst-behavior-sequence-transformer), read the history book by book and decide which parts matter for each candidate. If anything beats the trees, it is likely to be one of them.

Such contests are easy to rig without meaning to. Give your favorite more attempts at finding good settings, and it wins. So every configuration gets the same candidates, the same readers and the same twenty attempts, and we repeat each with three random seeds to see how much is luck. Twenty is a modest number, and a neural network might deserve more. We chose what we can afford to give to everyone.

A challenger replaces LightGBM only if it is *clearly* better: the gain has to exceed what chance would produce. On a tie, we keep the simpler model, because someone has to run it.

We will put the app online before this contest, not after. Building the app proves that every feature can really be computed for a visitor. Finding out that one can't, after training eight approaches on it, would mean training them all again.

## The last touches

The best order is not yet the best list. Sorted by score alone, the top ten might be ten books by the same author. Each choice is defensible, and together they are useless.

So we finish with a few rules. We leave out the books the visitor named, in any edition. We pick the ten one at a time, each time weighing how good a book is against how much it resembles the ones already picked, a method called [MMR](/docs/glossary/#mmr-maximal-marginal-relevance). And we allow at most two books per author and two per series. All this will lower our accuracy score a little, since that score doesn't reward variety. We think a reader does.

Finally, each book gets its reason: we find the one among the visitor's own books that lies closest to it on retrieval's map, and say "because you loved" that one. It is an honest hint about similarity. It isn't a full account of how the ranker decided.

## The final exam

Only now do we open window C and report how the whole chain does, next to each simple method, with [intervals](/docs/glossary/#paired-bootstrap) that show how sure we can be. We will also remove parts one by one, to see which of them earned their place.

One row in that table matters most to us: readers for whom we pretend to know only five to seven favorite books. That is as close as this dataset can get to the person who opens [the app](/docs/app/).
