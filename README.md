# ShelfSense

ShelfSense recovers the demand that stockouts hide in quick-commerce stores, forecasts it as a
range, turns the range into daily order quantities for each store, and tests in simulation whether
those orders are better.

**Status:** in development. Demand recovery is measured, and nothing after it is yet. On hidden known
sales, days 63 to 90, the chosen method was off by 14.9% (WAPE), against 21.6% for simple scaling and
37.6% for raw sales. In total it came out 2.4% too low. It passed its gate, set before the run:
[the report](docs/gates/G2.md).

The full plan is in [docs/PRD.md](docs/PRD.md).

## Data credit

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) by
Dingdong-Inc, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Paper: <https://arxiv.org/abs/2505.16319>.

The dataset is not included in this repo.

## License

The code is licensed under [Apache-2.0](LICENSE). The dataset keeps its own license, above.
