# Prompt design and provenance

## Scope

The released prompt bundle covers every textual serialization used by the policy: the navigation
contract, benchmark action contract, current-observation summary, Grounding-DINO query, selected
history frames, landmark regions/spatial cues, and the structured RAG wrapper. LOC is deliberately
not converted into a language-agent prompt: the paper defines it as a conditional topology-derived
embedding, so `loc_status.txt` is an audit rendering only.

The Qwen2.5-VL decoder in this project consumes fused soft tokens through `inputs_embeds` and ends
in a discrete action head. It does not generate a chat response. We therefore preserve the paper's
classifier architecture instead of adding a second text-generation policy or asking for visible or
hidden chain-of-thought. The navigation and action contracts are encoded with the shared text
encoder and prepended to the raw instruction tokens in the `[NAV]` segment. RAG templates are
encoded into `[RAG]`; the learned `[OBS]`, `[HIS]`, and `[LOC]` segment markers remain unchanged.

## Design evidence

The wording in this repository is original. The following official papers and repositories were
used to identify stable interface principles rather than copied as templates. Revisions were
verified on 2026-07-29.

| Source | Venue/status | Official implementation evidence used | Revision |
|---|---|---|---|
| [NavGPT](https://ojs.aaai.org/index.php/AAAI/article/view/28597) / [code](https://github.com/GengzeZhou/NavGPT) | AAAI 2024 | Separates planning, action selection, history update, candidate IDs, backtracking, and explicit completion. | `b3fc8a21b8a1f66b09dde833bcfc25767ef1962d` |
| [NavGPT-2](https://arxiv.org/abs/2407.12366) / [code](https://github.com/GengzeZhou/NavGPT-2) | ECCV 2024 | Uses labeled instruction/history/current-view/candidate fields and constrains selection to enumerated directions. | `1f535cbeedfe2aad0a94925a0f9a613fe857f211` |
| [DiscussNav](https://sites.google.com/view/discussnav) / [code](https://github.com/LYX0501/DiscussNav) | ICRA 2024 | Separates expert roles, compresses history, estimates route-clause completion, and validates predicted candidates. | `1b0c926c25e78122f0459ef50fd87a3889b64580` |
| [NaVid](https://pku-epic.github.io/NaVid/) / [code](https://github.com/jzhzhang/NaVid-VLN-CE) | RSS 2024 | Pairs historical/current visual context with an explicit navigation task and action vocabulary; its model uses `[HIS]`, `[OBS]`, and `[NAV]` separation. | `ce2f804a43fb23f1d52431ec24be1acf74c3f4f4` |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Official model release | Recommends structured role/content messages and `apply_chat_template` for generative use, including multi-image/video inputs. Our classifier retains role/field separation but cannot use the generative chat path without changing the paper architecture. | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |

These sources converge on five decisions adopted here:

1. Separate the task role, instruction, observation/history, candidates, and completion contract.
2. Enumerate only legal action identities and reject fabricated actions.
3. Preserve temporal order while compressing history into task-relevant evidence.
4. Make STOP semantics explicit and bind both paper benchmarks to the released `<=20m` success contract.
5. Keep internal reasoning latent for a trained classifier; expose auditable inputs and outputs
   instead of requesting free-form chain-of-thought.

## Template-to-code mapping

| Model input or trace | Templates | Code path |
|---|---|---|
| `[NAV]` policy contract plus raw instruction | `navigation_system.txt`, `action_contract.txt` | `prompts.py`, `models/policy.py` |
| Current-frame history descriptor | `observation_summary.txt` | `models/temporal.py` |
| Frozen sparse grounding query | `grounding_query.txt` | `models/temporal.py`, `perception.py` |
| `[RAG]` auxiliary memory | `structured_history.txt`, `history_frame.txt`, `landmark.txt` | `models/temporal.py` |
| LOC diagnostic trace | `loc_status.txt` | `models/policy.py`; the model input remains `e_t^loc` |

Both the release mirror and packaged copies are compared byte-for-byte in the test suite. Prompt
rendering is strict: missing or unexpected fields fail before training/evaluation. Inference JSON
records the navigation contract, per-step structured history prompt, and LOC audit context.
Configuration validation also tokenizes the complete navigation/action contract and rejects a
`prompts.navigation_max_tokens` value that would silently truncate it.

Adding the navigation contract changes the policy input sequence without changing state-dict
shapes. Older checkpoints therefore remain loadable for migration checks, but reported experiments
must train or fine-tune a prompt-aware checkpoint rather than treating an older checkpoint's output
as comparable.
