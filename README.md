# abstain-triage

A support-ticket classifier that **knows when to say "a human should look at this"**, and backs that with a statistical guarantee. Pure Python standard library, no installs.

## The idea

A normal classifier always answers, even when it is guessing. `abstain-triage` wraps a small Naive Bayes model in **split conformal prediction**. Instead of one label, it returns a *set* of labels sized so that the true label is inside the set at least `1 - alpha` of the time.

- Set has exactly one label: the ticket is routed automatically.
- Set has several labels: the model abstains and shows the candidates to a person.

So you choose the miss rate (`alpha`) and the tool works out how many tickets it can safely route by itself.

## What is different about it

Conformal prediction is a known technique, so this is not a new method. The fresh angle is the packaging:

- The guarantee is calibrated on **your** labelled data, not assumed.
- It is a tiny, readable, dependency-free implementation (about 150 lines) that turns "model confidence" into a concrete **auto-route vs. human-review** decision.
- It ships with a seeded synthetic ticket generator whose categories deliberately overlap, so you can see the behaviour straight away.

## Run it

```bash
python -m abstain_triage demo --alpha 0.1
```

Sample output (seed 0, 3000 synthetic tickets):

```
alpha=0.1  (promise: the true label is in the set at least 90% of the time)
test tickets          750
empirical coverage    88.0%
handled automatically 91.5%
accuracy on those     86.9%
plain Naive Bayes     83.7% accuracy on everything
average set size      1.09
```

Tighten the promise and it abstains more:

```bash
python -m abstain_triage demo --alpha 0.05
# coverage 94.4%, handled automatically 77.5%, accuracy on those 92.8%
```

Coverage is a guarantee on average, not on each run. With only 750 test tickets the measured number moves a couple of points either side of the target, which is what you see above. The test suite checks it stays within 3 points across five seeds.

## Use your own tickets

Two CSVs with columns `text,label`: one to train on, and a *separate* one to calibrate on.

```bash
python -m abstain_triage run --train train.csv --calibrate cal.csv --alpha 0.1 \
  "I was charged twice for my subscription" "app freezes and I cannot login"
```

```
auto   billing                        I was charged twice for my subscription
human  bug, login                     app freezes and I cannot login
```

## How it works

1. `model.py` trains multinomial Naive Bayes and returns class probabilities.
2. `conformal.py` scores each calibration ticket with `1 - p(true label)` and takes the `ceil((n+1)(1-alpha))/n` quantile `q`.
3. For a new ticket, every label with `1 - p(label) <= q` goes into the set.

## Limits

- The guarantee is marginal and assumes calibration and new tickets come from the same distribution. It says nothing about any single ticket.
- With very little calibration data the tool keeps every label, so it abstains on everything instead of over-promising.
- The built-in data is synthetic. Real tickets need real labels.

## Tests

```bash
python -m unittest discover -s tests
```

## License

MIT, see `LICENSE`.
