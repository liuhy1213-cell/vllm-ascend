# IQuest-Q1 hybrid KV cache with Mooncake

IQuest-Q1 has 25 full-attention layers, 63 sliding-window layers and one
BF16 EAGLE draft layer. The draft and full-attention layers share a logical
block table. They keep separate BF16 and MXFP8 storage. The sliding layers
form three groups of 21 that reuse only the MXFP8 part of the pool.
This reduces active KV usage for long prompts without requantizing the draft.
The engine can still reserve the same amount of device memory.

## Enable the layout

Use the V2 runner, LBNHC layout, 512-token blocks, MXFP8 KV, a 4096-token
sliding window and EAGLE. Set both `c8_full_mx_scale_alg` and
`c8_swa_mx_scale_alg` to 1. The planner checks the layer types, page sizes,
head counts and model configuration. It requires TP4 or TP8 with PP, PCP
and DCP all set to 1.

For a single engine, enable the hybrid KV cache manager. For disaggregated
prefill and decode (PD), deploy the same code to both engines. Set
`--no-disable-hybrid-kv-cache-manager` on both and merge these fields into
each engine's existing `--additional-config` JSON object.

```json
{
  "iquest_hma_pd": true,
  "c8_full_mx_scale_alg": 1,
  "c8_swa_mx_scale_alg": 1
}
```

The PD option defaults to false. Use one `MooncakeConnectorV1`, with
`kv_producer` on prefill and `kv_consumer` on decode. In each connector's
`kv_connector_extra_config`, set both `prefill.tp_size` and `decode.tp_size`
to the local TP size. Use the same block size and TP size on both engines.
The tested setup uses eager execution and one speculative token. Layerwise
transfer is unsupported. Combined connectors and preemption have not been
validated end to end.

## Verify and disable

Check for `Q1 HMA groups=[26, 21, 21, 21], retaining native BF16 MTP`
on both engines. Send a prompt longer than the sliding window and verify
that the decode engine logs a KV transfer for the request. Compare token
IDs and log probabilities against a run with the manager disabled.

To disable hybrid caching, restart both engines with
`--disable-hybrid-kv-cache-manager`. Removing only `iquest_hma_pd` opts
out of the Q1 PD layout but leaves the generic manager setting unchanged.
