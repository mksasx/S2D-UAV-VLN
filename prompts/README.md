# Prompt bundle

This directory is the human-readable release mirror of the templates packaged in
`s2d_uav.assets`. Runtime defaults to the packaged copies so an installed wheel is
self-contained. Set `prompts.directory=prompts` to load these files explicitly; the loader
requires the complete bundle and rejects missing placeholders.

| Template | Runtime role |
|---|---|
| `navigation_system.txt` | Model-consumed policy role and observable-information boundary. |
| `action_contract.txt` | Model-consumed benchmark action order, reachability, and STOP semantics. |
| `structured_history.txt` | Model-consumed wrapper for Top-K grounded history. |
| `history_frame.txt` | Model-consumed selected-frame record. |
| `landmark.txt` | Model-consumed category, `xyxy` region, and five-dimensional spatial cue. |
| `grounding_query.txt` | Exact text query sent to the frozen sparse grounding provider. |
| `observation_summary.txt` | Model-consumed cached frame descriptor. |
| `loc_status.txt` | Audit-only rendering; LOC remains the topology embedding defined in the paper. |

The policy is a discrete classifier, not a free-form text agent. Consequently, these templates
do not request hidden chain-of-thought or textual action generation. Reachability is enforced by
the logit mask, and benchmark action order is validated in code.

See `docs/prompt_design.md` for the research basis, exact upstream revisions, and architectural
boundary.
