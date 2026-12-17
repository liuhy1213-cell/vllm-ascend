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

For disaggregated prefill and decode (PD), deploy the same revision and
model on both engines. Use a single non-layerwise `MooncakeConnectorV1`
with `kv_producer` on prefill and `kv_consumer` on decode. Both peer TP
sizes in `kv_connector_extra_config` must match the local TP size. Use
the same block size on both engines. The hardware runs used TP4 on one
node and TP8 across two nodes, with eager execution and one EAGLE token.

Check for `Mixed attention HMA groups=` and the expected widths on both
engines. Send a prompt longer than the sliding window and check for a KV
transfer on decode. Compare the output with HMA disabled. To disable HMA,
restart both engines with `--disable-hybrid-kv-cache-manager`.

## Limits

This planner defers to existing paths for unsupported cache specifications,
KV layer sharding, pipeline or context parallelism, combined connectors,
and dedicated sparse indexer or compressed caches. A sparse kernel that
reads a subset of history may still retain all historical KV. Estimate its
storage from the retained pages and any indexer state, not the number of
tokens read per step. Validate the allocator and transfer metadata before
using a new cache format.
