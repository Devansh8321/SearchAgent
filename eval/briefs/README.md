# Frozen research briefs (~10)

Inputs for `search-agent run --purpose task_seed`. Inspired by TB2.1 capability families and Terminal Bench 4 domain spread; **not** copies of those tasks.

| ID | File | Domain flavor |
| --- | --- | --- |
| B01 | `01-async-cancellation.md` | systems / asyncio |
| B02 | `02-html-xss-sanitizer.md` | web security |
| B03 | `03-distributed-nccl.md` | ML systems |
| B04 | `04-molecular-cloning.md` | science / protocols |
| B05 | `05-block-cipher-analysis.md` | crypto |
| B06 | `06-video-metrics.md` | media / CV |
| B07 | `07-jax-pretrain.md` | ML training |
| B08 | `08-ops-dispatch-cli.md` | operations |
| B09 | `09-broad-kubernetes.md` | broad control |
| B10 | `10-contradictory-brief.md` | adversarial / R00 |

Example:

```bash
.venv/bin/search-agent run "$(cat eval/briefs/01-async-cancellation.md)" \
  --purpose task_seed --out runs/seed-b01 --model "$SEARCH_AGENT_MODEL"
```
