# AGENTS.md

Shared workflow rules live here. `.codex/agents/*.toml` contains role-specific
duties and configuration, not copies of these rules.

## NeuroAnalysis project rules

This independent repository adopts the [NeuroAnalysis rules](E:/NeuroAnalysis/AGENTS.md),
[data contract](E:/NeuroAnalysis/docs/data_contract.md), [integration policy](E:/NeuroAnalysis/docs/integration_policy.md),
and [analysis organization policy](E:/NeuroAnalysis/docs/analysis-organization.md).
The [registry](E:/NeuroAnalysis/registry/features.toml) records adoption and evidence.
On another machine, resolve these documents from its NeuroAnalysis checkout.
Edit and version imaging work here. Keep project-specific methods in `src/`.
Notebooks expose processing stages and intermediate values; batch scripts call the
same functions with the same scientific defaults. Keep one maintained implementation.

## Scientific decisions and evidence

- Define the biological or operational question, the quantity measured, and what
  result would count as success before tuning a method. Explain inputs, outputs,
  assumptions and failure conditions at the level needed to assess the decision.
- Evaluate changes against the final readout. For example, a brighter display or
  a higher registration similarity score needs an independent check against the
  agreed anatomical or quantitative criterion. Keep failed cases and manual edits.
- After two successive changes to the same hypothesis fail to improve the final
  outcome, pause tuning. Describe the bottleneck and present at most three
  options, including reverting the changes or changing the approach.
- Record the rationale for thresholds, exclusions, interpolation, and changes to
  the agreed method. Bring a material change of scientific aim or method to the
  owner before implementing it. Keep the selected comparison inputs, settings,
  software versions and prior outputs identifiable in one plan/log.
- Extend the existing owner of a function, configuration, or report. Introduce
  a new module when it has a distinct responsibility. Keep display and batch
  calculations consistent and distinguish measured performance from estimates.

## Microscopy data

- Preserve original exports, sidecars, acquisition and channel IDs, and manual
  annotations. Record specimen preparation and acquisition identity separately.
  Treat ND2 slide sections and LifeCanvas SHIELD-cleared volumes as separate inputs.
- At import, check shape, channel mapping, axis order, voxel spacing and units.
  Record whether data are tiles or a stitched volume. Record the source of
  anatomical orientation and physical calibration. Label unknown values explicitly.
- Preserve the chain of crops, reorientations, resampling and registration between
  voxel, specimen and atlas coordinates. Record interpolation and transform direction.
  Keep viewer contrast and downsampled previews separate from quantitative intensity.
- Keep raw images on lab storage. Save requested results by specimen, analysis and
  version with input identity, parameters and quality checks. Use explicit opt-in
  caches for costly intermediates. Plan reads around the region or resolution needed
  for viewing and check memory use before claiming whole-volume performance.

## Scope and Integrity

- Make the smallest coherent change satisfying the request and existing contracts.
  Correctness does not authorize unrelated hardening, cleanup, or broader verification.
- Preserve unrelated user changes and existing public APIs unless their change is requested.
  Do not use destructive Git operations or modify generated outputs unnecessarily.
- No speculative abstractions, fallbacks, compatibility layers, dependencies,
  configuration, or unrelated refactoring. Report material out-of-scope issues instead.
- Preserve scientific equations, assumptions, parameters, units, shapes, and
  initial/boundary conditions unless explicitly changed by the request.
- Never weaken tests or tune tolerances, seeds, inputs, resolution, or duration merely
  to obtain a pass. Report necessary model changes and material approximations.
- Use English for code and technical documentation unless requested otherwise.
  Keep reusable numerical/model logic in `src/`; notebooks handle orchestration
  and experiment-specific analysis. Do not reorganize existing code unnecessarily.

## Inspection and Editing

- Use one agent by default, including with Astra. Delegation or independent review
  requires an explicit user request; complexity alone does not authorize it.
- Check `git status --short` once initially. Before editing a dirty file, inspect
  its relevant existing changes.
- Start from supplied paths, symbols, and established findings. Inspect only the
  implementation, contracts, and callers needed for the change.
- Use targeted searches and bounded output. Broaden only to resolve a specific
  missing location or dependency. Do not inventory or repeatedly scan the repository.
- Reuse already-read context and recorded results. Reread only when content changed
  or a specific unresolved question requires it. Inspect notebook source cells,
  not large outputs.
- Batch coherent edits. Review the task's diff before finishing; after corrections,
  inspect only the newly changed portions.

## Verification

- For new or substantially changed analysis and input/output functions in
  `src/`, add or extend focused tests and run them, as required by NeuroAnalysis.
  Prefer small deterministic inputs with known answers, such as a labelled voxel
  at an asymmetric location that reveals an axis swap or a missing channel.
- For documentation, verify the changed text and links. For other small changes,
  use a targeted check sufficient to resolve the concrete uncertainty.
- Full suites, package builds, benchmarks, notebook execution and dataset-wide
  validation require explicit scope. Report the evidence for synthetic behavior,
  real-export compatibility, interactive GUI behavior and scientific validity separately.
- For pytest, disable its cache and use a unique `--basetemp` under the OS temporary
  directory, outside the repository. Never use the temporary root itself or administrator
  privileges. Clean up after processes exit unless needed for diagnosis.
- Report remaining failures and unverified behavior rather than expanding verification.

## Plans, Logs, and Commits

- For substantial changes, create or reuse one
  `plan_and_log/YYYY-MM-DD-short-topic.md`.
  Substantial means coordinated subsystem changes, material API/data-format/
  scientific-semantic changes, or implementation spanning multiple sessions.
  Skip small fixes; file count alone does not qualify.
- Before source edits, record the goal, scope, and 3–5 implementation steps.
- At completion or handoff, record key decisions/deviations, checks actually run
  (or not run), and remaining work. Update mid-task only for material plan changes.
- Reuse the ongoing topic's record. Keep it concise; do not duplicate diffs,
  command output, or commit history. Do not update indexes or scan historical
  records unless needed for the current task.
- Planning does not authorize additional agents, broader inspection, or extra tests.
- Do not commit, amend, or push unless explicitly requested. When authorized,
  commit coherent milestones, include only task-owned changes, and include the
  relevant plan/log update with the code.

## Delegation and Waiting

- When delegation is requested, use the minimum necessary configured roles,
  disjoint scopes, one writer, and one verification owner. No recursive delegation
  or automatic Planner -> Implementer -> Reviewer pipeline.
- Handoffs contain only relevant constraints, code references, decisions, and results.
  Do not forward entire histories or duplicate completed investigation/execution.
- Reviewers inspect relevant code independently but reuse execution results.
  Follow-up review is limited to corrections for concrete findings.
- Prefer completion notifications; otherwise use the longest supported blocking wait
  and set its timeout explicitly within tool limits.
- Do not poll logs, intermediate files, process/GPU status, or agents for progress.
  Inspect intermediate state only when requested or prompted by a concrete failure signal.
- A wait timeout alone is not an execution failure. Continue waiting without restarting
  the job or launching diagnostics; keep execution deadlines separate from wait intervals.
- Collect final status and relevant output once. Do not invent extra work while waiting.
  Avoid routine progress narration unless requested or required by the host.

## Policy Updates

- When shared rules here change, inspect `.codex/agents/*.toml` once and update
  conflicting role instructions in the same change. Do not duplicate shared rules.
- Preserve role-specific duties, model, reasoning, sandbox, and permissions unless
  changing them is explicitly requested.
- Do not perform this synchronization audit during ordinary coding tasks.

## Completion

- Stop after the requested implementation, scoped diff review, required plan/log update,
  and any permitted check. Do not start another audit or seek optional broader validation.
- Report changes, checks actually run or "not run", material limitations, and the
  plan/log path when applicable. Never claim unrun checks passed or unverified behavior works.