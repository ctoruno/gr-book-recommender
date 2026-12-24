---
title: The app
description: What happens between your click and your ten books.
sidebar:
  badge:
    text: Planned
    variant: note
---

A table of scores can tell you that a recommender works. It can't tell you what it feels like to use. So the project ends in something you can try: name a few books, get ten back, and judge for yourself.

## A conversation in five to seven books

How many books should we ask for? With one or two, there is hardly anything to go on. With twenty, most people close the page. Five to seven is a compromise, and both models will be trained to live with it.

For each book, you say whether you *loved* it or *liked* it. The models learned from star ratings, so we translate: loved becomes five stars and liked becomes four. We don't ask what you hated, because the models have no way to use the answer. The two buttons on each result, "Already read" and "Not for me", are honest about that: they take the book off your list and look for others. They don't teach the system anything about your taste.

## What happens when you ask

1. Your books become a short reading history.
2. The user tower turns that history into a point on the map.
3. We set aside the books you named and, if you chose genres, everything outside them.
4. We take the 200 nearest books.
5. The ranker puts them in order.
6. The final rules pick ten and attach the reasons.

The position of step 3 is deliberate. It would be simpler to filter by genre at the end. But if you asked for poetry and only four of the 200 candidates were poetry, you would get four books. By filtering first, we get 200 candidates that are *all* poetry. The price is that the search has to handle a different catalog for each request.

The same code runs these steps here and in our evaluation. If it didn't, the scores on the ranking page would describe a different system from the one you are using.

## Your books stay with you

There are no accounts. The list of books you pick is kept in your browser and sent only when you ask for recommendations. That makes the app simpler and more private. It also means that it forgets you, and that we can't learn from how people use it.

## Why the page and the models live apart

The page you are reading is a set of plain files. It costs almost nothing to serve, and it is always awake. The models need a running computer with everything loaded in memory, and renting one around the clock for a small demo would be wasteful.

So we will separate them. The site stays static, and one page of it holds an interactive component that talks to the models over the internet. The models sleep when nobody needs them. The cost falls on the first visitor after a quiet period, who has to wait while they wake up. We will soften that by waking them as soon as you open the site, and by saying plainly what is going on if you still have to wait.

## Covers, and other people's kindness

A list of books looks bare without covers. The dataset contains links to Goodreads images, but using them would mean leaning on somebody else's servers without asking. Open Library offers covers openly, though it limits how many you may look up by ISBN. It also publishes its entire catalog for download, so we will match our books to its covers once, in advance, and ask only for the images. Books that don't match will get a plain placeholder.

What remains is to put all this somewhere the world can reach it, without unpleasant surprises. That is the subject of [deployment](/docs/deployment/).
