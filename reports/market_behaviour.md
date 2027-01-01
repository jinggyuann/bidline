# Market behaviour findings

From the market analyst's review of development terms. The sealed term was not used. Scripts are in `analysis/market/`, and the full output is in `reports/market_analysis_full_output.txt`.

**Bottom line:** bid in Round 1 Window 1 every time, starting low unless the section filled completely last term. Reappearing seats are real but aren't cheap until Round 2. Late e$10 outcomes are mostly unsold seats, not snipes.

## The six reasons students bid as they do

| Behaviour | Verdict | Evidence | What the model does |
|---|---|---|---|
| Prof popularity | Supported | R1W1 median variance: course 64%, prof within course 13%, section 20%, term 1%. Dearest to cheapest prof gap: typically e$9.66 | Anchor on course and prof; new profs shrink to the course |
| Lesson timing | Partly; cause untestable | Same-prof sections differ by about e$2.17 with similar seats. Section numbers don't predict price. Even perfect timing knowledge saves at most e$2.09 at the 90% level | Ignore section numbers; show the sibling price band |
| Seats left | Supported | Against 5+ seats: 1 seat +67%, 2 seats +41%, 3–4 seats +23%. Fades by round | Seat terms by round; wider range for one seat |
| Sniping | Not detectable | Seats do return, but drops can't be told apart from sniping. Early returns are mostly quota releases | Model seats by source; never advise drop and re-bid |
| Bidding with friends | Partly, thin windows only | Exact ties: 10.9% against 2.2% expected with 2 winners. Can't be told apart from shared advice | No feature |
| Inflation and mood | Partly | Same pairs since 2022-23 T1: median +10.7%, clearing +19.9%, about flat since 2024-25 T1. Term 2 runs +3.3%. A term mood feature added nothing | Term 2 flag and level shift; mood feature dropped; use the min-median gap |

The gap between min and median is a usable risk measure. In the widest third of sections, next year's min rose 19%. Last year's median then won 86% of the time, against 64% in the narrowest third, while last year's min won about 60% in both.

## Why late e$10 outcomes aren't snipes

- Of late windows with 1–2 seats, 74–93% had no bidder at all, and only 1.3–4.6% filled at e$10.50 or less.
- In filled Round 1A Window 1 sections with 1–2 seats, the median price was 1.71 times the R1W1 min, and 92% were at or above it.
- Dropping a hot seat paid at e$49 to re-bid at e$15 in Round 2 wins 41% of the time. It only pays if the seat is worth under about e$40 to you.

## Waiting against bidding early

Each cell is win rate and average price paid by winners, tested on 2024-25 T1 to 2025-26 T2 across 3,740 sections. Low start bids near the 30% setting in R1W1, then uses the 80% setting.

| Section type before R1W1 | Low start | First bid R2W1 | First bid 2AW1 |
|---|---|---|---|
| Hot, filled last term | 91% / e$45 | 70% / e$35 | 56% / e$17 |
| Hot, part filled | 98% / e$34 | 83% / e$33 | 71% / e$20 |
| Warm, filled last term | 89% / e$33 | 64% / e$21 | 56% / e$13 |
| Warm, part filled | 96% / e$24 | 73% / e$23 | 67% / e$15 |
| Mild | 94% / e$21 | 73% / e$18 | 67% / e$14 |
| Cold | 98% / e$14 | 79% / e$15 | 75% / e$13 |

## When bidding near the min is sensible

| Situation | Bid | Win rate | Verdict |
|---|---|---|---|
| R1W1, hot and filled last term | Last min +0 / +20 / +30% | 51 / 81 / 91% | Reckless at +0% |
| R1W1, warm and filled last term | Last min +0 / +20 / +30% | 46 / 77 / 87% | Reckless at +0% |
| R1W1, part filled | Last min +0 / +10% | 69–73 / 78–83% | Reasonable |
| R1W1, cold | About e$10.70–11.70 | 85–87% | Sensible |
| R1A W1, filled at 40+, 1–2 seats | R1W1 median ×1 / 1.25 / 1.5 / 2 | 32 / 66 / 82 / 94% | Reckless near ×1 |
| R1A W1, unfilled, 5+ seats | R1W1 min / median | 81 / 88% | Sensible |

## Strategy rules

1. Always bid in R1W1 if eligible; losing costs nothing.
2. Start low by default. It saves e$16–25 on hot sections for 1–5 points of win rate.
3. Start high only for a must-have section that filled last term.
4. Wait for Round 2 or 2A only for low-value sections: below about e$61 and e$82 on hot sections.
5. Never drop to re-bid.
6. Take a cheaper sibling section if the timing suits you.
7. Don't bid round figures: 31% of clearing prices sit on .00 or .01, so end in .02 or .90+.

## Data caution

`Before Process Vacancy` is measured at processing, so it includes seats dropped during the window. It exceeds the seats visible at open on 36% of later rows. Back-tests use `open_seats`, the estimate of what a student can actually see.

## What the data cannot answer

- Who dropped or re-bid, or when within a window.
- Individual bids, except with 2–3 winners.
- The true timing effect.
- What a section is worth to a student.
- Whether a late seat is usable, given restrictions and class start.

Still worth confirming: whether the refund cap follows the round of the drop or of the win, and whether `Opening Vacancy` is visible when a window opens.
