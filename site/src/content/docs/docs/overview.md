---
title: Overview
description: What we are building, and the four habits that keep us honest.
sidebar:
  badge:
    text: In progress
    variant: caution
---

Imagine a friend who has read everything. You name five books you love, and they hand you ten more. They don't hand you the ten most famous books, because you know those already. They don't hand you five sequels to the same series either. And when you ask why, they have an answer: "because you loved that one."

We want to build that friend. This page explains the shape of the system and the habits we follow while building it. The pages after it take one part each.

## What we have to work with

Our raw material is the UCSD Book Graph, a public research dataset collected from Goodreads: about 2.36 million books and 229 million records of someone putting a book on a shelf, reading it or rating it. It ends in 2017, so our friend stopped reading that year. That is fine for learning how recommenders work, and it is a real limit on the demo.

## Why two models and not one

Suppose we had one excellent model that looks at a reader and a book together and says how well they match. To recommend anything, we would have to run it on every book in the catalog, for every request. The visitor would leave long before we finished.

The obvious escape is a cheaper model. But a model cheap enough to scan the whole catalog has to ignore a lot, such as whether you have just finished the second book of a trilogy.

So we use both, one after the other:

1. **Retrieval** scans the catalog quickly and keeps 200 plausible books. It uses a [two-tower model](/docs/glossary/#two-tower-model-dual-encoder-dssm).
2. **Ranking** looks at those 200 with much more care and puts them in order.
3. **Re-ranking** applies rules that a model shouldn't have to learn, such as "never recommend a book the reader just gave us".

The price of this design is a hard ceiling. If retrieval misses a book, no later step can bring it back. That is why we will measure retrieval separately, and why it gets a page of its own.

## Habit 1: learn from the past, test on the future

Most of us learned to test a model by shuffling the data and hiding a fifth of it. For a recommender, that leaks the future. The model would learn from what a reader did in 2017 and then be asked to "predict" 2016, already knowing which books were about to become famous.

We cut by date instead. Everything before a cutoff is for learning, and everything after it is for testing. The scores will look worse than a shuffled test would give, and they will be closer to what a visitor experiences. The [data page](/docs/data/) shows how far this rule reaches. It is further than it first seems.

## Habit 2: simple methods go first

Is finding a quarter of a reader's future books good? The question has no answer by itself. If simply recommending popular books does nearly as well, our clever model has earned very little.

So before the neural network, we will build three simple methods and score them on exactly the same readers and books. A well-known study tried to reproduce published neural recommenders, and found that many lost to well-tuned simple methods ([Dacrema et al. 2019](/docs/references/)). So this is a real contest. It costs us some time, and it may cost us a flattering headline: if a simple method wins, we will ship it and say so.

That last point is a rule of the project. A part is finished when it is correct, can be reproduced and is reported. It doesn't have to win.

## Habit 3: write each feature once

A model learns from inputs such as "how much of this reader's history is fantasy". We compute that number twice in the life of the project: once while training, over millions of rows, and once when a visitor clicks a button. If the two computations differ even slightly, nothing crashes. The recommendations just get quietly worse, and nobody gets an error message.

The usual temptation is to write the second version later, in a hurry, inside the web app. We will write every feature once, in one shared package, and use it in both places. A test will push the same reader through both paths and demand identical numbers. The cost is some discipline early on: a feature that the web app can't compute is a feature we can't have.

## Habit 4: anyone can run it again

Notebooks are wonderful for exploring and treacherous for producing results, because their cells can run in any order. We explore in notebooks if we like, but every result comes from a script with fixed inputs and a fixed random seed. The scripts write their scores to files, and this site will read those files. Nobody types a result into a page by hand.

Most of the work runs on an ordinary laptop. This is a one-time project, not a service that retrains itself every night, so we rent a graphics card only for the steps that need one.

## Where we go next

Every choice above depends on one thing: knowing what was true at a given moment. That turns out to be the hardest question we can ask of this dataset, so it is where we begin. Continue with [the data](/docs/data/).
