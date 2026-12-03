+++
title = 'An Elegy for Engineering'
date = 2026-12-01
slug = 'todo'
description = 'TODO'
tags = ['ai', 'swe']
draft = true
+++

I started writing code by hand again and life is (mostly) good

my philosophical position
- "executable poetry" in undergrad
- in grad school, "building beautiful abstractions"
- loss.backward() is a beautiful abstraction
- spark is a beautiful abstraction
- AIDE gave me lots of opportunities to think about beautiful abstractions, internal and external
    - workspaces -> how to expose datasets and other persistent storage transparently?
    - how to enable flexibility in environments while reducing platform-level storage costs

why i turned
- everyone else is doing it -> dont want to get left behind
- speed is most important thing, this is not production code
    - code doesn't matter, only outputs; no maintenance
- its easy + fun sometimes (vibe coding book)
- its feels good to produce a lot of stuff

the condition of sitting there, opening a new file, and starting from scratch is almost intolerable
- big things are hard

little things are hard too
- queue example in recent post on sycophancy (concurrency)

started feeling this in research too: https://www.anthropic.com/research/agents-judgment-calls

existing examples of engineering atrophy: "concrete manifestations of atrophy"
- see above, little things and big things

section: anatomy of a doomed personal resistance

engineering isn't all sunshine and rainbows. it is hard. it hurts. the problem is that this difficulty, the pain, is also what makes it fun, worthwhile.
this is the primary thing that AI takes away, in a way that is difficult to overcome.

a good heuristic: can i work with claude code without having to continue an existing session? this implies some properties are met:

- the feature / bug fix / technical debt paydown etc. is well-scoped
- I have enough context myself that I know what to do next; its not just me asking claude "uh... ok claude, whats next?" and rolling with what it suggests

even this is something of a weak heuristic because coding agents are able to automatically discover and infer the relevant context from only very poorly described tasks and objectives