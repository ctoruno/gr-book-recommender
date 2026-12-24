---
title: Retrieval
description: Finding 200 plausible books in a very large catalog, quickly.
sidebar:
  badge:
    text: Planned
    variant: note
---

A visitor has named five books. Somewhere in the catalog are the ones they would love next. In this step we don't need to know which is best. We need a list of 200 that contains the good ones, and we need it in milliseconds.

## First, something to beat

Before the clever model, we will build three simple ones. Each captures a different idea of what a recommendation is:

- **[Popularity](/docs/glossary/#popularity-baseline)** recommends what everyone is reading. It knows nothing about you, and it is surprisingly hard to beat.
- **[Matrix factorization](/docs/glossary/#matrix-factorization--implicit-als)** looks only at who read what. It finds readers with habits like yours, without knowing what any book is about.
- **[Content similarity](/docs/glossary/#content-based-filtering)** looks only at the descriptions. It finds books that sound like the ones you named, without knowing whether anyone enjoyed them.

The last two make opposite bets, on behavior and on content, and each fails where the other works. Behavior says nothing about a book with few readers. Content can't tell a masterpiece from an imitation with a similar blurb. Our model will try to use both, so it has to beat both to be worth its trouble.

## Turning books and readers into points on a map

Picture an enormous map where every book is a point, and similar books sit near each other. If we could place a reader on the same map, recommending would be easy: look at what is nearby.

A [two-tower model](/docs/glossary/#two-tower-model-dual-encoder-dssm) learns such a map. One network, the book tower, turns a book into a point. Another, the user tower, turns a reading history into a point. We train them together, so that readers land close to the books they went on to read.

What makes this fast is that the towers never look at each other until the very end. We can place all the books on the map in advance, and only the visitor has to be placed when they arrive. What makes it limited is the same thing. The model can't notice a detail such as "this is the sequel to what you just read", because it never sees the reader and the book side by side. We accept that here, because the ranking step exists to repair it.

## What the book tower reads

The book tower will combine a book's description, tags, author, genres and a few numbers such as its length.

The description needs the most thought. We could count words, but then "gripping" and "page-turner" would have nothing in common. We could train a language model on our own data, which would fit best, but every training step would change the meaning of every description, and we would pay to recompute them all. We will take a [sentence model](/docs/glossary/#sentence-transformers) that already understands English, run it once and save the result. It isn't tuned to the taste of readers, and we accept that in exchange for a cost we can afford.

The tower also gets the book's identity, so it can learn what no description says. That is dangerous: identity is such an easy answer that the model could memorize famous books and ignore everything else. So during training we will hide it at random, a trick called [ID dropout](/docs/glossary/#id-dropout-dropoutnet). The model then has to learn to manage without it, which is exactly the situation of a new book.

## Why the user tower doesn't know who you are

The classic method learns a separate set of numbers for every user. It works well for people who were there during training. None of our visitors were.

So the user tower will never see a user's identity, only a list of books: the last 50 at most, averaged, with more weight on the recent and the well-loved ones. Averaging is crude. It forgets the order, and a reader who loves both space opera and military history may land somewhere in between. More elaborate networks handle both problems, at a higher price in computation and tuning. We start with the version that is simple and works for strangers.

One gap remains. The people in our data have often read dozens or hundreds of books, and a visitor gives us five to seven. A model that has only seen long histories would be lost. So for a good share of the training examples, we will [cut the history down](/docs/glossary/#history-truncation-augmentation) to a handful of books, and the model will practice on the situation it is going to face.

## Learning from what readers didn't choose

To learn that a reader belongs near one book, the model must also learn what they belong far from. Comparing against the whole catalog at every step would be exact, and far too slow.

There is a neat shortcut. We train on thousands of reader–book pairs at a time, so for each reader, the books of all the others can serve as [the wrong answers](/docs/glossary/#in-batch-negatives). They cost nothing extra, since we have computed them already.

But look at who ends up in the role of wrong answer. A bestseller appears in many pairs, so it gets pushed away again and again, simply for being popular. The model would learn to avoid good books because they are well known. The remedy is the [logQ correction](/docs/glossary/#logq-correction): we work out how likely each book was to show up as a wrong answer, and adjust its score to compensate.

It is easy to get this subtly wrong. We limit how many examples each heavy reader contributes, which changes how often each book shows up. The correction must use those real odds, not the simple count of readers.

## Searching the map

With 200 candidates to find, we need the nearest books to a point. Large companies use approximate search, which is faster and sometimes misses. We expect a catalog small enough to compare against every single book in milliseconds, so we will use [exact search](/docs/glossary/#faiss-flat-ivf-pq) and have one less thing to tune.

A small detail matters here. We remove the books a reader already knows *before* taking the top 200. If we did it afterwards, the list would fill up with books they have read, and little would be left.

## How we will know if it works

The main question is simple: of the books a reader went on to read, how many are in our 200? That is [Recall@200](/docs/glossary/#recallk), and it is the ceiling for everything that follows.

We will compare against the full catalog. Many papers save time by ranking the right book among a hundred random ones, but that shortcut can reverse the order of two models ([Krichene & Rendle 2020](/docs/references/)).

We will also look at the groups that an average hides: rarely read books, and above all readers with only a few books, since they resemble our visitors. And if the two-tower model loses to a simple method, it gets one more round of improvement with a time limit. After that, we use whichever did best on validation data.

Whatever wins, it hands us 200 plausible books in a rough order. Making that order good is the job of [ranking](/docs/ranking/).
