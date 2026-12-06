# Turn value-network selection (on-policy validation error)

Hand MAE in pots on on-policy end-of-turn states of the three validation flop pairs (`val3`: Kc7h7d/JsTc9c, Qc8c3s/Tc6c4c, AcJh6h/AdKhTh; held-out side, not the G.4 test pairs), 1,000 states each.

| Network | v0 | v1 | v2 | Mean |
|---|---|---|---|---|
| `final_multi_d256L4h8` (graded in `../g4final`, 0.0282) | 0.01351 | 0.00941 | 0.01205 | 0.01166 |
| `op40_d256L4h8_b` | 0.01087 | 0.00767 | 0.01051 | 0.00968 |
| `op40_d256L4h8_long` | 0.01047 | 0.00749 | 0.01015 | 0.00937 |
| **`op40_d256L4h8_long2` (frozen, `choice.json`)** | 0.00988 | 0.00715 | 0.00996 | **0.00899** |

- `turn_freeze_eval_val3_v*.json`: the freeze job's scores (picked the winner, 2026-12-01).
- `final_eval_*`, `sweep_eval_*`, `op40_*eval_*`: earlier selection rounds.
- The on-policy states and training shards these were computed from were removed by the scratch purge on 2026-12-06; the scores are what remains.
