# Event Source Evidence Design

## Goal

Make TP, PP, EP, CP, and PD reports prove that they are the complete event
projection of one canonical validated configuration. A report must reject
missing families, missing or duplicated workload invocations, forged tensor
shapes, and configuration evidence copied from another model or workload.

## Canonical source evidence

Add a frozen `EventSourceEvidence` containing the immutable `ModelConfig`,
`WorkloadConfig`, `WorkloadSeries`, `ParallelConfig`, `TopologyConfig`, and
pipeline-layer tuple. Its constructor calls `validate_configuration` with the
retained source objects and requires the returned series and pipeline allocation
to match exactly. All production event builders create one evidence object from
their canonical `ValidatedConfiguration` and retain it in their report.

`ParallelEventReport` continues to expose `parallel` and `pipeline_layers` for
compatibility, but requires both to equal its evidence. `PDTransferReport`
requires its parallel lattice, node slots, and PD config to equal the evidence.
`ParallelEventBundle` requires all five reports to retain equal evidence and
requires that evidence to match the bundle parallel and topology.

## Completeness and shape validation

Each communication report derives an exact event-signature multiset from its
evidence:

- TP: every non-empty phase, pipeline stage, activation boundary, and primitive
  required by `tp_profile` when `tp > 1`.
- PP: every non-empty phase and adjacent stage boundary when `pp > 1`.
- EP: every non-empty phase, pipeline stage containing MoE layers, and
  dispatch/combine boundary when `ep > 1`.
- CP: every pipeline stage for prefill when `cp > 1`.

The actual and expected signature multisets must be identical. Every event must
contain exactly the canonical invocation IDs and indices for its phase, in
canonical order. Validation also recomputes local active tokens, element count,
element bytes, and repeat count from the evidence. EP additionally requires
`top_k`, `payload_hidden`, and `ep_payload_mode` to equal the exact model and
parallel values, preventing coordinated factor changes that preserve their
product. Existing event validation continues to prove primitive traffic
arithmetic and group metadata.

PD payload rows retain the same source evidence so a bundle cannot mix PD rows
with another workload. Public report validation rebuilds the canonical KV
placement, requires exactly one row for every canonical rank in linear order,
and recomputes both effective and block-allocated prompt bytes for each rank.
The selected payload and byte-granular P2P traffic must agree, so missing,
duplicated, and coherently altered byte rows are rejected.

## Worked golden helper

`tp_events_for_uniform_decode` no longer returns a canonical
`ParallelEventReport`. It returns a frozen `UniformTPDecodeSummary` that retains
its layers, batch, steps, hidden size, element bytes, TP degree, and profile. It
requires exactly one family for each activation boundary and profile primitive;
each family must contain the ordered `steps` invocation rows with
`active_tokens=batch`, `element_count=batch*hidden_size`, the retained element
bytes, `repeat_count=layers`, and the retained TP group metadata. `tp=1` or
`steps=0` requires an empty event tuple. It reuses the same collective arithmetic
and preserves existing aggregate properties such as `events`,
`send_bytes_per_rank`, and audit text. This keeps arbitrary exact integer worked
examples without pretending that they came from the production configuration
gateway.

## Testing

Regression probes clear whole TP, PP, and CP reports; remove one TP/EP family;
remove or duplicate a phase invocation; forge an element shape or EP factor;
remove, duplicate, or coherently alter PD rows; and mix reports from
configurations that differ only in model hidden size or workload prompt. Worked
summary probes clear events, remove a family or invocation, and alter retained
inputs after rows are built. All probes must fail at public dataclass
construction. Existing Task7, Task8, and full-suite tests must remain green.
