# Mixed MXFP8 and BF16 hybrid KV cache

The V2 planner can group attention layers by the history they retain while
preserving each layer's storage format. It uses local cache specifications.
The model name, TP degree and number of layers do not select this path.

## Layout

Full-attention layers use one logical block table. The MXFP8 layers and
BF16 layers occupy disjoint storage. A sliding-window group can reuse the
MXFP8 slots of a free block. All groups draw IDs from the same pool, so they
cannot overwrite another group's live block.

With F full MXFP8 layers and S sliding-window layers, the planner creates
`ceil(S / F)` sliding groups. It distributes layers round-robin, keeping
each group within the F available slots. The bytes per block are the sum
of the full layers' page sizes, including BF16 pages and MXFP8 scales.

For example, IQuest-Q1 has 25 full MXFP8 layers, one BF16 draft and 63
sliding layers. Its group widths are 26, 21, 21 and 21. With five full
MXFP8 layers, two BF16 layers and eleven sliding layers the same algorithm
produces 7, 4, 4 and 3. These are layout examples, not model presets.

## Enable and verify

Use the V2 runner, LBNHC layout, `--kv-cache-dtype mxfp8` and
`--no-disable-hybrid-kv-cache-manager`. Keep the existing
`c8_full_mx_scale_alg` and `c8_swa_mx_scale_alg` settings at 1.
No model-specific flag is required. The runtime checks for uniform full
MXFP8, full BF16 and sliding MXFP8 specifications, compatible local heads,
unpadded pages, equal block sizes and one sliding window length.

## Disaggregated prefill and decode

Deploy the same revision, model and block size on both engines. Set
`--no-disable-hybrid-kv-cache-manager` on both sides. A template that sets
`--disable-hybrid-kv-cache-manager` needs that flag replaced. Keep the
connector configuration, including any store and offload children.

Use non-layerwise `MooncakeConnectorV1` directly or as a child of
`MultiConnector`. Set `kv_producer` on prefill and `kv_consumer` on decode.
The P2P connector reads its own `kv_connector_extra_config`. Each side
must match its own TP setting. Prefill TP must be a positive
multiple of decode TP. PP, PCP and DCP must each be one on both sides.
The scheduler checks layer order, window sizes, global KV head count and
per-head page sizes before accepting mixed KV. Upgrade both endpoints together.

CPU tests simulate the data copies for TP8 to TP1/2/4/8. The TP1 decode
test used two independent TP8 EP8 prefill replicas, 16 decode ranks with
EP16, a maximum graph capture size of 384, a decode batch budget of 384
tokens and 64 sequences per rank. Both variants used a decode context
limit of 131072 tokens.

| Example deployment | Prefill | Decode | Validation |
| --- | --- | --- | --- |
| Two nodes | TP8, DP1 | TP8, DP1 | Inference |
| Four nodes | TP8, DP1 on each prefill node | TP8, DP2 | Configuration and planning for both decode ranks |
| Four nodes | TP8, DP1 on each prefill node | TP1, DP16 | 64K prompts, serial token comparison and 128 concurrent requests |

These examples use the P2P connector and a non-layerwise
`AscendStoreConnector` with Mooncake storage. Decode also uses
`PreemptOffloadConnector`. Its CPU budget counts the shared allocation
once, including the BF16 region. The two-node templates use eager prefill
and graph decode with one and five speculative tokens respectively.

The connector factory resolves each implementation, including aliases.
Each child must implement `SupportsHMA` and opt into the mixed layout
through `supports_mixed_attention(cfg)`. The check runs with the child's
configuration. Only the PD transport declares
`produces_kv_transfer_params = True`. The planner requires exactly one
such transport because the composite has one set of PD handoff parameters.
An additional connector must handle shared storage, distinct page sizes
and clipped window blocks before opting in. The order of children still
matters for load priority.

Check for `Mixed attention HMA groups=` and the expected widths on both
engines. Send a prompt longer than the sliding window and check for a KV
transfer on decode. Compare the output with HMA disabled. To disable HMA,
restart both engines with `--disable-hybrid-kv-cache-manager`.

With a matching remote prefill, decode can reuse a longer local full
attention prefix while fetching missing sliding pages from the producer.
The receiver matches those pages by absolute prompt position, including
pages before the dense hit. A missing source page fails the transfer.
With an active store consumer, use the common hit boundary. The worker
checks neutral scale values after layout resolution and before registering
shared storage.

## Limits

This planner defers to existing paths for unsupported cache specifications,
KV layer sharding, pipeline or context parallelism, unsupported connectors,
and dedicated sparse indexer or compressed caches. A sparse kernel that
reads a subset of history may still retain all historical KV. Estimate its
storage from the retained pages and any indexer state, not the number of
tokens read per step. Validate the allocator and transfer metadata before
using a new cache format.
