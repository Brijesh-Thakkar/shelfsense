# 0006: Facts that can be read in more than one way

Date: 2026-12-23. Status: accepted, before the third reading below was measured.

## The problem

The PRD says that 97.9% of sales are multiples of 0.1, but not which sales it counted. Two readings
were measured first, both of sales above 0, and neither matched: 97.77% of daily sales and 99.56% of
hourly sales.

## The rule

- One last reading is measured: daily sales with zero-sales days included. No others will be tried.
- If it rounds to 97.9%, it is the matching definition. The profile shows all three readings and
  says which one matches.
- If it does not, the fact is marked FAIL and `docs/data-profile.md` is not committed.
- The expected value and the rounding stay as they are in both cases.

## Limit

Trying several readings makes a chance match more likely. That is why the profile always shows the
readings that did not match as well.
