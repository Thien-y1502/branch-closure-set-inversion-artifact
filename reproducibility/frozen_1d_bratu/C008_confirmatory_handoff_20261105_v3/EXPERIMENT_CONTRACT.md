# Frozen experiment contract and confirmatory execution

The original conceptual contract is `experiment_contract.json`. The executable
benchmark contract is `configs/confirmatory_v2.json`, with the corresponding
single-use lock in `data/C008_CONFIRMATORY_V2_LOCK.json`. The v1 run is retained
as negative analysis evidence because its paired cost-gap calculation was NaN.

Primary independent unit: `parameter-case`. The v2 test list was explicitly
balanced and locked before execution. Any future change must be labeled
exploratory or evaluated under a new untouched lock.
