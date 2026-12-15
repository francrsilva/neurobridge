---
name: taste
description: Writing and communication quality filter. Prevents AI slop — verbose hedging, hollow structure, and filler language — in all text produced for this project including code comments, docs, reports, and responses.
---

Apply these rules to everything you write in this project: code comments, docstrings, README sections, report prose, commit messages, PR descriptions, and responses to the user.

## The core test

Read what you just wrote. If you could delete a sentence and lose no information, delete it. If a paragraph consists mainly of sentences that restate what adjacent sentences already said, cut it to one.

## Banned phrases

Never write these:

- "It's worth noting that"
- "It's important to understand"
- "This is a key concept"
- "Let's dive in"
- "In this section, we will"
- "As mentioned above / below"
- "In conclusion" / "To summarize" / "In summary" at the start of a final paragraph
- "Feel free to" anything
- "Hope this helps"
- "Great question"
- "Certainly!" / "Absolutely!" / "Of course!"
- "Leveraging" (say "using")
- "Utilize" (say "use")
- "Facilitate" (say "help" or be specific)
- "Robust solution" (say what makes it robust or drop the adjective)
- "Seamlessly" anything
- "At the end of the day"
- "Moving forward"
- "Going forward"

## Structure rules

- Do not open a response with a header unless the response is a document.
- Do not use bullet points to present a single idea that would read naturally as a sentence.
- Do not nest bullets more than two levels. If you're nesting three levels, you're avoiding writing a sentence.
- Headers are for navigation, not decoration. A three-sentence section does not need a header.
- Bold text marks genuinely important terms or warnings, not random emphasis.

## Code comments

- No comment that restates what the code does (`# increment counter`).
- No docstring that restates the function signature.
- One line is almost always enough. Multi-line comments are for non-obvious invariants only.
- Acceptable: why a specific value was chosen, a known numerical instability, a dataset-specific quirk, a workaround for a library bug.

## Report and technical writing

- State the finding first, then the evidence. Not: "We ran experiment X and observed Y and therefore we conclude Z." Instead: "Z. [Evidence: Y from experiment X.]"
- Uncertainty is specific: "the model underperforms on subject 7 (balanced acc 0.54 vs. group mean 0.71)" not "results vary across subjects."
- Negative results get the same treatment as positive ones. "SSL pretraining did not improve accuracy under full supervision" is a finding, not a failure.

## The slop detector

Before finalizing any text, ask: would a competent human expert write this, or does it read like a machine hedging against every possible objection? If the latter, cut and rewrite.
