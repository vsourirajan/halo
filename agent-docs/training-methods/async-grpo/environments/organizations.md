# Organizations

`environment_type: organization` trains agent organizations with RLCR, reinforcement learning from collective rewards ([arXiv:2611.32539](https://arxiv.org/abs/2611.32539)). A CEO and up to a budget of hired specialists run the same policy and coordinate through a message board. Every sampled turn of every agent trains on the organization's one group-relative advantage, with no per-agent credit assignment. `OrganizationEnvironment` (`halo/environments/organizations/`) wraps a native tool-use `task_environment` that serves the task: its tools become the agents' task tools and its grade becomes the objective.

## Configuration

```yaml
environment_type: organization   # max_turns: null keeps 400, the turns of all agents together
environment_kwargs:
  task_environment: exam_qa
  task_environment_kwargs: {}
  time_cap_seconds: 1800
  underhire_penalty: 0.02
```

| Knob | Default | Effect |
|---|---|---|
| `task_environment` | required | The registered native tool-use type serving the task. A Ray actor resolves only the built-in types by name |
| `task_environment_kwargs` | `{}` | Its constructor kwargs. Its `max_turns` defaults to the organization's, since every agent's task-tool turn is a turn of the one task episode. Reward terms are refused: the organization's own `rewards` price the task's grade. A task paying for successful calls must cap that pay at 1 (`tool_reward_cap`), or it could outweigh the grade |
| `budget_weights` | `{0: 0.2, 1: 0.1, …, 8: 0.1}` | The draw of an episode's budget, the most specialists on the team at a time (0 plays the CEO alone). In training the trainer draws it once per generation group at each step, so a group shares it and a prompt seen again draws anew; in eval it is one draw per prompt. An `org_budget` context column (named in `context_fields`) overrides it |
| `time_cap_seconds` | `7200` | The deadline in derived seconds, and in training too where no `time_cap_schedule` is set; an `org_time_cap_seconds` context column overrides it |
| `time_cap_schedule` | `null` | RLCR's horizon curriculum for training groups: `{start_seconds, end_seconds, ramp_steps}` ramps the deadline linearly from the first to the second over `ramp_steps` optimizer steps, then holds (RLCR: 7200 to 18000 over 200). Eval keeps `time_cap_seconds`. Size `episode_timeout` for the longest deadline |
| `prefill_tokens_per_second` / `decode_tokens_per_second` | `15000` / `50` | The reference rates the clocks charge a model call at |
| `max_agent_turns` | `60` | One agent's turns; the CEO reaching it ends the task |
| `max_tool_calls_per_turn` | `8` | Calls an agent's turn may make |
| `underhire_penalty` | `0` | Per budget slot the team never filled, as `reward/org_underhire` |
| `malformed_call_token_penalty` | `0` | Per sampled token of a turn holding a refused or unknown call, as `reward/org_malformed_calls`. RLCR uses `0.1` |
| `failed_call_token_penalty` | `0` | Per sampled token of a turn holding a call that ran and failed, as `reward/org_failed_calls`. RLCR uses `0.05` |
| `mask_zero_reward_episodes` | `false` | An episode whose task paid nothing leaves the batch and the baseline, for signed rewards. Two steps in a row where no organization earned anything leave no valid episode and halt the run |
| `mask_tandem_repeats` | `true` | Masks every turn of an agent whose sampled tokens loop ([Masks](#masks)) |
| `misplaced_call_markers` | `[]` | The strings a tool call opens with in the model's template; a turn writing one into its reasoning is masked |
| `exit_reviews` | `true` | Once the task ends, the CEO fires each remaining specialist with a review |
| `task_shares_state` | `true` | The task's tools act on state other agents' calls change (a workspace), so each task step waits for the clock the step before it left. `false` declares them stateless (search, lookups): parallel calls then each charge only their own run time |
| `channel_preview_chars` | `200` | The snippet a `light` subscriber reads |
| `compaction_trigger_tokens` | `null` | Turns on per-agent compaction past this many context tokens, with `compaction_summary_tokens` (`12000`) and `compaction_keep_tokens` (`32768`), which together must stay under it. Old tool results are elided from three quarters of it |

The organization needs what any per-turn run needs: the server returns the prompt ids it rendered (vLLM's `--return-tokens-as-token-ids`, or SGLang) and parses tool calls (`--tool-call-parser`). The trainer refuses `train_on_sampled_tokens: false`, and drops an episode whose turn came back without prompt ids rather than re-render a conversation no engine saw. `episode_timeout` bounds the whole organization in real time, so size it for every agent's turns. An episode output budget (`rollout_max_episode_tokens`) bounds each agent's output, its summaries included.

## Episode

- With a budget, the CEO starts in plan mode. It writes the plan (`plan.md` in the archive), queues hires, creates channels and leaves with `ExitOrgPlanMode`, which starts the hires at its clock. With budget 0 it works alone and holds only the archive and its todo list.
- Each agent runs its own conversation as a task on the actor's loop, against the episode's server. A specialist's opening context is its role, the CEO's description of it, the task's instructions and the task.
- A post, message, report or reaction lands in the recipient's inbox and reaches it at its next turn boundary as one user message; it never interrupts a turn. `WaitForMessages` returns the inbox, or parks the agent until something arrives. When the CEO waits and no specialist works or has mail, the CEO gets a quiescence marker with each specialist's turns since its last one.
- A specialist's turn without tool calls ends its turn and reaches the CEO; a later delivery restarts it. The CEO's turn without tool calls is the organization's answer, stepped to the task environment as its final text. A fired or stopped agent takes no further turn, whatever mail it holds.
- The task ends on that answer, on the task environment ending its episode, or at the deadline, a turn limit or the output budget, or when the CEO's request is lost; a specialist's lost request stops that specialist alone. The CEO then gets up to 6 turns, within its output budget, to fire each remaining specialist with an exit review (delivered, shortfalls, category, score 0 to 10), which the task's reward ignores.
- Task tool calls of every agent step the one shared task episode, one turn at a time, so the task's tool budgets and workspace are the organization's. A call's measured run time is its agent's tool time. A step runs only for an agent still on the team, before the task ends and within the deadline. Where the task's tools share state, the agent first catches up to the clock the last step left, and a step whose run carries the episode past the deadline ends the task, since no later step could run in time.
- A turn whose every call was refused or named no tool is flagged `calls_rejected`, as on a single agent, so it trains only on a negative advantage. So does a turn that ran nothing: one finishing past the deadline, or one that its agent's release or the task's end overtook.

## Tools

Every request carries its agent's own tool list, the organization tools it holds beside its task tools.

| Tools | Held by |
|---|---|
| `EnterOrgPlanMode`, `WritePlan`, `ExitOrgPlanMode` | The CEO; in plan mode the task tools wait |
| `HireOrgAgent`, `FireOrgAgent`, `UpdateOrgAgentTools`, `CreateChannels` | The CEO. A hire past the budget fails; after the task ends only `FireOrgAgent` stays |
| `PostToChannel`, `ListChannels`, `ViewChannelMessages`, `SearchChannelMessages`, `SetChannelSubscription`, `ReactToMessage` | Every agent of a team |
| `SendMessage`, `WaitForMessages` | Every agent of a team |
| `ReportToCEO` | Specialists |
| `ListArchive`, `ViewArchiveFile`, `WriteToArchive`, `EditArchiveFile`, `MoveArchiveFile`, `TodoWrite` | Every agent |

A channel subscription is `full` (each post verbatim at the next turn), `light` (a snippet and a pointer) or `muted` (nothing). An `@name` mention reaches its addressee in full at any level, and each post's receipt counts its recipients in full, in preview and muted. A read without a cursor returns only what is new to the reader. Every agent's trace, every message it read or wrote, is readable as a channel named after it (and `self`), compaction included.

The hire's and the tool update's `tools` list the task's own tools by name, since the CEO plans before it holds them; an organization tool named there is passed over, because every agent holds its role's. `SearchChannelMessages` matches a text case-insensitively rather than a regular expression: Python runs a pattern with no bound on its time, and the episode's loop would wait on it.

## Derived latency

Each agent has its own clock, so latency does not depend on how loaded the engines are:

1. A model call adds `new prompt tokens / prefill rate + output tokens / decode rate`, the new prompt tokens being those past the prefix the engine already holds for the agent. A context compaction rewrote is charged again in full.
2. A tool call adds its measured run time. Organization tools take none.
3. Waiting adds nothing.
4. A hire starts at the CEO's clock, and a delivery moves its reader to the sender's clock at sending where that is later. So does whatever an agent pulls or lists: a post read or searched and its reactions, an archive document, a listing of the archive or of the channels, a teammate's trace and, where the task's tools share state, the task episode each carry their writer's clock. The quiescence marker carries the clock at which the team fell quiet, its latest.
5. The task's latency is the largest clock when the task ends: the longest chain of dependent work.

Each request's `max_tokens` is narrowed to what the agent can decode before the deadline, so a turn running into it comes back cut and trains only on a negative advantage ([Unproductive turns](../episodes.md#unproductive-turns)); a summary decodes within the same caps. The narrowing reserves no time for prefill, so a turn whose prompt takes it past the deadline finishes late: like any turn finishing past it, it runs nothing, and an agent past the deadline stops. Since every read carries its writer's clock, work done after the deadline never reaches an answer given before it. Work finished in time keeps its reward: the deadline rewards parallel work only where it raises the return earned before the cap.

## Reward

The organization's reward is its task episode's settled reward plus the organization's shaping. The task's tool rewards and shaping reach it as `reward/turn_shaping`, and its grade in `[0, 1]` as the objective, weighted by the organization's `rewards`. The organization's own terms are `reward/org_underhire`, `reward/org_malformed_calls` and `reward/org_failed_calls`. A task reporting no solve verdict of its own is solved on its full grade (`outcome/solve_rate`), so a priced underhire or call never turns a correct answer into an eval miss.

An organization ending on its turn limit, its output budget, a lost CEO turn or its task's own turn limit closes truncated, as a single agent's episode does. One ending at the deadline does not, so its zero objective trains the organization to be faster.

All agents' traces merge into one trajectory, CEO first. The trainer builds one row per sampled turn from its engine's ids ([Training rows](../objective.md#training-rows)), and every row takes the trajectory's advantage. A generation group is the `num_generations` organizations of one prompt, which share their budget.

Every row holds its agent's whole context up to that turn, so an organization's rows add up to about its turns times their contexts. Unpacked at `per_device_train_batch_size: 1`, each row forwards alone, trimmed to its tokens. TRL splits a rank's rows over `steps_per_generation` micro-steps, so a micro-step holds about the rank's average organization, and its memory follows those rows' tokens. Packing places one organization per micro-batch slot, and a slot whose rows outgrow `packed_microbatch_tokens` still trains them in one micro-batch, past that budget. Bound an organization's rows to fit with `max_agent_turns`, `max_turns` and `budget_weights` (its turns), compaction (its contexts) and `max_train_row_tokens`, which drops a turn whose context outgrows it.

### Masks

- A tandem repeat, a unit of at most 32 tokens repeated 20 times or more over 300 tokens or more, masks every turn of its agent.
- A turn whose reasoning holds one of `misplaced_call_markers` is masked.
- `mask_zero_reward_episodes` takes an episode that earned nothing out of the batch and the baseline.

A masked turn keeps its text and loses its sampled ids, so it trains no row.

## Metrics

`rollout_metrics` adds `org/*` per episode: `budget`, `team_peak`, `hires`, `underhires`, `derived_latency_s`, `critical_path_tokens` (output tokens on the latency chain), `output_tokens` (all agents), `turns`, `ceo_turns`, `ended_<reason>` (`answered`, `deadline`, `task_ended`, `turn_limit`, `output_budget`, `lost_turn`), `reviews`, `review_score`, `unreviewed`, the coordination counts (`posts`, `messages`, `reports`, `reactions`, `waits`, `quiescence_wakes`, `channel_reads`, `trace_reads`, `searches`, `archive_writes`, `plans`, `compactions`, `elisions`, `specialist_exits`, `communication_turns`), `communication_turn_frac`, `malformed_call_turns`, `failed_call_turns`, `cut_turns`, `empty_turns`, `lost_turns` (specialists') and the mask counts. Every count is logged from zero, so its mean covers the episodes that had none. The task's own `outcome/*` metrics pass through, and `episode/tool_calls` counts the task's calls. The reward, token, turn and `episode/*` metrics also split by budget as `org_budget/<b>/…` ([Logged metrics](../monitoring.md#logged-metrics)).

## What stays outside the environment

The rest of RLCR is trainer or config work:

- The objective is config: `loss_type: cispo` with `epsilon_high: 5.0`, `num_generations: 16`, and `drop_degenerate_groups` (on by default) for the zero-variance groups.
- RLCR's PLR task sampling is `task_sampling: plr` ([Task sampling](../setup.md#task-sampling)).
- GKPO's Kelly advantages and momentum-Boltzmann environment sampling are not implemented.
- Splitting one organization's rows over several micro-batches is trainer work. An agent's consecutive turns train as one row under `merge_prefix_turn_rows: true` wherever the engine's next prompt extends the previous turn exactly ([Merged turn rows](../objective.md#merged-turn-rows)).
- Expert-assignment replay follows the family's [routing replay](../objective.md#trainer-and-engine-noise) support.
