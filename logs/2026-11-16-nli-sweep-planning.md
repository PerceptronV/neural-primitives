# Requested model sweep


## 16 November 2026 — requested sixteen-model sweep; axes awaiting clarification

User requested `{8,16,64,128} × {256,128,64,32}` and asked whether simultaneous training fits on H100. Both physical GPUs were verified idle NVIDIA H10080GB HBM3 (81,559MiB each); host reports431GiB available. Previous4-slot/16-symbol full-batch allocation was5,796.67MiB and8-slot allocation9,630.03MiB. These measurements suggest room for multiple small processes, but do not establish concurrent throughput or capacity for64/128 recurrent slots. Do not extrapolate small-run memory into a validated large-run resource claim.

An explicit clarification asks whether axes are program slots × vocabulary (consistent with earlier4×16 notation) or vocabulary × network width. Large differences in recurrent compute/memory make this clarification necessary before choosing configurations. No sweep jobs, new checkpoints or model changes launched. Once clarified, retain latest baseline soft Gumbel/soft validation and0.5 endpoints unless the user specifies otherwise; independently profile memory/throughput and schedule bounded concurrency rather than assuming all16 fit simultaneously. This is a pending request, not an approved architecture interpretation or resource-feasibility result.
