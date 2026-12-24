---
title: Deployment
description: Putting it online without surprise bills, and without publishing what isn't ours.
sidebar:
  badge:
    text: In progress
    variant: caution
---

A project on a laptop can be correct and still be invisible. This page is about making it public, and about the things that can go wrong when we do. Two parts exist already: the foundation of the code, and this site. The rest is a plan.

## Why the documentation came first

Most projects write their documentation at the end, when the details are half forgotten and the failed attempts have been tidied away. We built the site before any model. Each new part is finished only when its page says what was done, what came out, and what didn't work.

This costs time at every step. It also means you can see, at any moment, how far along we really are. That is what the badges are for.

## How this site is built

The site has two jobs: long pages of text now, and one interactive page later. A blog tool would struggle with the second job, and a full web application would be a heavy way to do the first. We use Astro with its documentation theme, Starlight. It turns text files into plain web pages, and it lets us place an interactive component on the one page that needs it.

Before a change is published, a machine checks that the site builds and that every link from one page to another leads somewhere, down to the individual glossary entry. It doesn't check links to other websites. Broken links are how documentation begins to rot, and nobody notices them by hand.

Two things turned out differently from the first draft of the plan:

- **The draft had a page for our decision log.** That is a list of every choice, one entry each. It helps us keep track, but a list of decisions doesn't teach anyone why they were made. These pages do that job instead.
- **The draft had its own rule for skipping needless builds.** The rule suggested in the host's documentation compares a change with the previous build. On a new branch there may be no previous build, the comparison finds no difference, and the build would be skipped just when we need it. We noticed this in a simulation. Then we noticed that, without the decision log, we no longer needed a rule of our own.

## The foundation of the code

The first piece of work was a scaffold without a single model in it: a package, automatic checks on every change, and a small command called `doctor`, which tells us whether the outside services we depend on can be reached.

One choice there is worth explaining. Our tests are forbidden to use the network, and one that tries fails immediately. A test that quietly depends on somebody else's server fails when their server does, and teaches you to ignore failing tests. The price is that we need made-up data to test on. That suits us anyway, because real reading histories belong to real people.

## Two homes

The site will live on Netlify, which is good at serving files. The models will live on Modal, which rents computers by the second and lets them sleep. Putting everything in one place would be tidier, but then the pages would have to wait for the models to wake up, and you would stare at a blank screen before reading a word.

A public service that starts computers on demand is also a way to receive a large bill. So we will set limits at several levels: a small maximum number of machines, a limit on how often one person may ask, and a monthly budget that stops everything when it is reached. If the demo ever becomes popular, it will go to sleep before it becomes expensive. For a personal academic project, that is the right way to fail.

## Never change what you have published

When the models are ready, we will pack everything the app needs into one numbered folder: version 1, then version 2, and so on. The common alternative is a folder called "current" that we overwrite with each improvement. It is convenient until something breaks, and you can no longer say which model produced yesterday's answer.

So a version is never modified. To improve something, we publish a new one and point the app to it. We will use more storage than we strictly need, and in return we can always go back.

We will also deploy exactly the model we evaluated. It is tempting to retrain at the end on all the data, including the test period, since more data usually helps. But then the scores we report would belong to a different model, one that nobody has tested.

## What we will not publish

The dataset is offered for academic use, and it may not be redistributed or used commercially. We therefore publish what we learned from it, and not the data. You will find aggregate results here, and the app will show titles, authors and short reasons. You won't find raw files, anyone's reading history, book descriptions, or the trained models themselves.

This has a cost for you: to reproduce the project, you will have to download the dataset yourself. The code to do the rest will be [in the repository](https://github.com/ctoruno/gr-book-recommender).

That is the whole course so far. If a term was unfamiliar along the way, the [glossary](/docs/glossary/) explains it, and the [references](/docs/references/) lead to the original papers.
