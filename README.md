# Claims Reserving Back-Test: Do the Textbook Methods Actually Work?

Most reserving projects stop at "here is my chain-ladder estimate". This one checks the answer.

The CAS Loss Reserving Database holds US motor (private passenger auto) Schedule P data for 1988–1997 **with the
future already filled in**: every accident year is followed for 10 development years. So I value each triangle at
31 December 1997, estimate the outstanding reserve with four standard methods, then compare each estimate with the
claims that were **actually paid** afterwards.

**Stack:** Python · pandas · NumPy · SciPy · matplotlib. All four methods and the Mack standard error are written
from scratch in [`src/reserving.py`](src/reserving.py) (no reserving library).

---

## Results

### Industry level (82 insurers combined, $ billions)

| Method | Reserve estimate | vs actual |
|---|---:|---:|
| **Actual** (paid up to development year 10) | **15.49** | – |
| Chain ladder on paid claims | 17.00 | **+9.7%** |
| Chain ladder on incurred claims | 13.45 | **−13.2%** |
| Bornhuetter-Ferguson | 18.99 | **+22.6%** |
| Cape Cod | 18.13 | **+17.0%** |

Mack's standard error for the paid chain ladder was $0.70bn (a 4.1% coefficient of variation). The actual outcome
landed **2.2 standard errors** away.

### Company level (82 insurers back-tested one at a time)

| Method | Median error | Median absolute error | Within ±10% | Most accurate for |
|---|---:|---:|---:|---:|
| Chain ladder (paid) | +14.9% | 19.8% | 27% | 26% of companies |
| **Chain ladder (incurred)** | **−1.0%** | **15.0%** | **34%** | **46% of companies** |
| Bornhuetter-Ferguson | +23.4% | 25.5% | 21% | 11% of companies |
| Cape Cod | +21.1% | 22.7% | 28% | 17% of companies |

**Mack's 95% interval contained the actual outcome for only 69.5% of companies**, not 95%.

![Company errors](reports/figures/company_errors.png)

---

## Why every method missed: each one's assumption broke

![Drivers](reports/figures/drivers.png)

1. **Paid chain ladder over-reserved because claims were paid faster.** The share of final losses paid in the first
   year rose from 36% (1988) to 42% (1996). The chain ladder assumes future years develop like past years, so it
   applied old, slow payment patterns to fast-paying recent years and projected too much still to come. You can see
   the trend directly in the triangle: the first-year factor falls from 1.92 to 1.70.

   ![Age-to-age factors](reports/figures/age_to_age_factors.png)

2. **Bornhuetter-Ferguson over-reserved the most because its starting assumption went stale.** BF needs an a-priori
   loss ratio. I took it from the five most mature years (about 83%), but final loss ratios fell steadily to 68% for
   1997 as rates improved. BF leans hardest on that prior for the youngest years, which hold most of the reserve.
   Cape Cod estimates its loss ratio from all years, so it does better than BF, but it still assumes one flat
   ratio across a decade when the ratio was falling.

3. **Incurred chain ladder was nearly unbiased for the typical company, but under-reserved the industry by 13%.**
   It uses case reserves, which react to the current year, so it handles the payment speed-up better. But case
   reserves were strengthened through 1994 and then eased. Applying the strengthened-era factors to the eased
   years under-projected. Its median company error is close to zero, but the largest insurers carried the
   under-reserving: the 10 biggest groups hold 95% of the industry reserve and were under-reserved by 14%, while the
   other 72 were over-reserved by 6% in total.

4. **Mack's error bars are too narrow.** Mack measures the randomness of development *if the pattern is stable*. It
   says nothing about the pattern itself changing (calendar-year effects like payment speed-ups, inflation, or
   reserving philosophy). Those are exactly what drove the errors here.

   ![Mack calibration](reports/figures/mack_calibration.png)

![By accident year](reports/figures/industry_by_accident_year.png)

### What I'd take into a reserving role

- **Run paid and incurred side by side.** When they disagree by 25% (as here), the gap is information: something
  in payment speed or case reserving has changed. Investigate before picking a number.
- **Diagnose the triangle before trusting it.** A trend down a column of age-to-age factors is a warning that the
  chain ladder's core assumption is failing.
- **Refresh BF priors with pricing information** (rate changes, trend), not old loss ratios.
- **Treat Mack's interval as a lower bound** on uncertainty, and add judgement for model and calendar-year risk.

---

## Method

- **Data:** [CAS Loss Reserving Database](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p),
  private passenger auto (`ppauto_pos.csv`), net of reinsurance, amounts in $000. 146 insurer groups. I kept 82
  with clean data: positive premium in every year, no negative paid losses, positive first-year paid and incurred,
  and at least $5m of premium over the decade.
- **Valuation:** only the cells known at 31 Dec 1997 (the upper triangle) are used for estimation.
- **Actual reserve:** cumulative paid at development year 10, minus paid to date. Year 10 is close to fully
  developed for motor, but a small tail may remain.
- **Methods:**
  - **Chain ladder:** volume-weighted development factors, no tail factor.
  - **Bornhuetter-Ferguson:** a-priori loss ratio = chain-ladder ultimate loss ratio of accident years 1988–1992.
  - **Cape Cod:** the loss ratio is estimated from all years, weighted by "used-up" premium.
  - **Mack (1993):** standard error of the paid chain ladder, including the covariance between accident years in
    the total. The 95% interval is lognormal.
- **Incurred chain ladder reserve** = incurred ultimate minus paid to date, so it is comparable with the others.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py          # downloads the CAS file on first run
```

Outputs go to `reports/`: by-year industry reserves, a company-level back-test table and its summary, and the figures.

```
src/reserving.py   chain ladder, BF, Cape Cod, Mack standard error
run.py             data cleaning, industry + company back-test, figures
reports/           CSV results and figures
```

*Author: Souvik Mitra · MSc Financial Data Science (Distinction), University of Surrey ·
[GitHub](https://github.com/mitrasouvik1111-spec)*
