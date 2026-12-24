---
title: The data
description: Turning millions of messy shelves into something a model can learn from, without letting it see the future.
sidebar:
  badge:
    text: Planned
    variant: note
---

It is tempting to treat data preparation as the chore before the interesting part. In a recommender, it is where most of the interesting mistakes are made. Almost every decision on this page changes what the model believes a "reader" and a "book" are.

## Getting 229 million rows onto a laptop

The dataset comes as compressed text files, where every record repeats the name of every field. That is easy to read and painfully slow to search: each question means parsing all the text again.

We could load it into a database server, but we will write this data once and never update it, so a server would be machinery without a purpose. Instead we will convert it to Parquet, a format that stores each column separately and compressed. Asking "how many books were read in 2015?" then touches two columns instead of all of them. The price is one long conversion at the start, done in small pieces so that it fits in memory.

The original files are never changed. If we make a mistake, and we will, we can always start again from the same place.

## What is a book?

*Pride and Prejudice* has hundreds of editions, and Goodreads gives each its own record. If we keep them separate, two bad things happen. The evidence for one novel is scattered over hundreds of weak signals. And the model discovers that the paperback is wonderfully similar to the hardcover, and recommends one to people who finished the other.

So we will merge editions into *works* before anything else, and recommend works. We lose the differences between editions, such as a celebrated new translation. For our purpose that is a fair trade.

We will also keep only books in English, since that is the language of the demo. Some records probably don't say what language they are in. We don't know yet how many, and we will look before choosing a rule.

## What does it mean to like a book?

Nobody in this dataset pressed a button saying "recommend me more of this". We have to infer it, and there are three candidates:

- **Any shelf counts.** This gives the most data, but it includes the "to read" shelf, where good intentions go to rest.
- **Only high ratings count.** This is the clearest signal, but many people read without rating, and we would discard all of them.
- **Reading counts.** Somebody chose the book and finished it.

We take the middle road: a book counts when it was read, and the rating, if there is one, says how strongly. The weakness is that some people finish books they dislike, which is why we keep the rating close at hand. This kind of evidence is called [implicit feedback](/docs/glossary/#implicit-feedback).

We will then set aside readers and books with fewer than five such signals, because a model can learn little from one lonely data point. Removing a reader can push a book below five, and the other way round, so we repeat until nothing changes. Raising the bar would make our scores look better, but only by excusing us from the hard cases.

## Cutting time into three

Here is the shuffle problem again, more slowly. Suppose we shuffle all the reads and hide a fifth of them for testing. It is the first thing most of us learn to do, and here it would quietly ruin the experiment. The model would train on what a reader did in 2017, and then be asked to "predict" what they did in 2016. It would look brilliant, because it had already seen the future. So we cut by date instead: learn from the past, test on what came after.

Two pieces, past and future, would be enough for one model. We have two, and the second learns from the output of the first. If both learned from the same period, the ranking model would see retrieval at its most confident, on books it had already memorized, and would trust it far too much. So we need three windows:

| Window | What it is for |
|---|---|
| **A**, the earliest | Teaching the retrieval model |
| **B**, the next | Teaching the ranking models, and choosing between them |
| **C**, the last | Reporting the final result, and nothing else |

Window C deserves its strictness. Every time we look at a test score and change something because of it, the test becomes a little more like training. So no choice may depend on window C. We will only report it.

The cost is that the retrieval model never learns from the most recent years. It will meet books in window C that did not exist when it was trained, just as a real system would.

## The future leaks in through the side door

Cutting the reads by date is not enough. The dataset also tells us each book's average rating and number of ratings, and it is natural to use them. But those numbers were collected at the end, in 2017. A model that sees them in 2015 knows which books are going to be hits.

So we won't use them as inputs. Every count, average and filter will be recomputed from what was known before the window starts, including the list of books we are allowed to recommend. It means building most tables several times, once for each cutoff.

There is one exception, and you should know about it. Readers' shelves also give each book its tags, such as "cozy mystery" or "space opera". They exist only as they stood in late 2017, so we can't rebuild them for an earlier date. We could throw them away, but they describe books in a way nothing else does. We will keep them, and report every main result both with and without them, so you can judge how much they matter.

## A question we haven't answered

All of this assumes we know when somebody read a book. The dataset offers four dates: when the book was added to a shelf, when the record changed, when the reader says they started, and when they say they finished. They can be missing, and they can disagree. A book added in 2014 and read in 2017 carries both years.

We could pick the most convenient one and move on. Instead, the next piece of work is to measure how often each date is missing or implausible. Only then will we choose the rule and draw the borders between A, B and C.

Once we know who read what, and when, we can start guessing what they will read next. Continue with [retrieval](/docs/retrieval/).
