# BIK Fork — Operating Model

This is BIK's patch fork of [getzep/graphiti](https://github.com/getzep/graphiti).
Full context (failure modes, bench harness, decision log) lives in
**cdb_tqs → `docs/GRAPHITI.md`**.

## Branch roles

| Ref | Role |
|---|---|
| `main` | untouched upstream mirror (monthly `sync-upstream.yml` PR, no auto-merge) — never commit here |
| `bik/<version>` | patch line on an upstream **release tag** (never on main/prereleases); deliberately small patch set, every commit references a ticket and is an upstreaming candidate |
| `v<version>-bik.N` tags | what cdb_tqs pins in requirements (immutable — reproducible builds & rollbacks) |
| `bik/main` | pointer to the latest validated patch line (repo default branch) |

`git log v<version>..bik/<version>` shows exactly our diff vs. upstream.

## Current patch set (bik/0.31.2, tag `v0.31.2-bik.2`)

The twelve commits of `bik/0.29.2`, carried over to upstream v0.31.2
(cdb_tqs#2884, tag `v0.31.2-bik.1`), plus entry 9 below (cdb_tqs#3128, tag
`v0.31.2-bik.2`). `bik/0.29.2` (tag `v0.29.2-bik.3`) is the line before.


1. `fix: serialize Neo4j DateTime/Date/Time in to_prompt_json` (cdb_tqs#470)
2. `fix: scope node-dedupe candidates per entity + validate LLM picks` (cdb_tqs#773 v1)
   — env knobs: `NODE_DEDUP_CANDIDATE_LIMIT` (5), `NODE_DEDUP_COSINE_MIN_SCORE`
   (0.75), `NODE_DEDUP_FUZZY_JACCARD` (0.95)
3. `fix: reject family/variant name-extension merges` (cdb_tqs#773 v2)
   — `NODE_DEDUP_REJECT_NAME_EXTENSION` (default on; conversational-memory
   deployments should disable)
4. `feat: exact-only dedup for identifier-like entity types` (cdb_tqs#773 v3)
   — `NODE_DEDUP_EXACT_ONLY_TYPES` (comma-separated labels; `'*'` = all types
   → LLM node dedupe disabled, v4)
5. `feat: relaxed second-lookup key for exact-only resolution` (cdb_tqs#773 v4.1)
   — cosmetic variants (hyphen/space, trailing punctuation, DIN prefix)
6. `feat: EDGE_DEDUP_EXACT_ONLY — keep distinct facts between identical
   endpoints` (cdb_tqs#773 v5, fixes F9) — edge merge only via the verbatim
   fast-path; LLM fact-dedupe **and contradiction-invalidation** are disabled
   (consumers must clear stale edges themselves on document re-processing)
7. `feat: GRAPHITI_FORCE_REASONING_MODEL — treat tier-alias deployments as
   reasoning models` (cdb_tqs#843, F12) — upstream 0.29 gates the reasoning
   effort/verbosity behind `model.startswith('gpt-5'|'o1'|'o3')`
   (`openai_client.py`, both `_create_structured_completion` and
   `_create_completion`). Azure/gateway deployments are addressed by a tier
   alias (`"high"`/`"low"`), so the gate is always False → the configured
   effort silently never ships and the API falls back to its default
   (`medium`) — a regression vs. 0.22, which forwarded it unconditionally.
   Env flag (read at call time, no import-timing trap) forces the gate open.
   **Known limitation:** effort resolution keys on the alias string, so it
   cannot detect a gpt-5.5 deployment (which needs `'none'`, rejects
   `'minimal'`); safe for the current gpt-5 / gpt-5-nano deployments (both
   accept `'minimal'`). A real alias→model-family lookup is a follow-up.
8. `feat: keep node summaries in the source language` (cdb_tqs#864) — the
   summary prompts never receive `custom_extraction_instructions`, so on
   German documents the LLM summary path drifted to English (~16–26 % of
   summaries measured on the LJ chlorine KA, while facts — which do carry the
   cdb_tqs extraction directive — were at 0 %). Adds a source-language rule to
   `summary_instructions` (snippets.py; also marks the English example as
   format-only) and to `_entity_episode_summary_system_prompt`
   (extract_nodes.py). No new env knob — the rule is universal (keep the
   source language); fact/name language stays governed by the env-configurable
   extraction instructions in cdb_tqs.
9. `feat: compact third-lookup key for exact-only resolution` (cdb_tqs#3128)
   — `NODE_DEDUP_COMPACT_KEY` (default off). With the exact-only policy,
   spelling variants of one name (`CE-T22-KL2` / `CE-T22KL2`, a name with and
   without quotation marks or brackets) stayed separate nodes. The switch adds
   a lookup on the name without separators, after the exact and the relaxed
   one, among the candidates already fetched. Two guards: a separator between
   two digits is kept (`10-0` is not `100`), and nodes whose types contradict
   each other are not merged. First tag with it: `v0.31.2-bik.2`. Measured with
   the graph extraction bench of cdb_tqs: name duplicates 1.6 % → 0.7 % of the
   entities on the synthetic corpus and 6.0 % → 0.4 % on the customer corpus,
   fact faithfulness and coverage unchanged.

Validation status (2026-07-17, independently re-verified 2026-07-21/22 —
full adversarial scan of every edge + source-fidelity samples + inverse
coverage): **rollout AC met with the full stack v1–v5.**
gpt-5: 0.74% clearly-incoherent (4/542), recall canary 20/25.
gpt-5.4: 0.18% (4/2282) at 4x edge density, recall 16/25.
Zero number hallucinations in either run. Down from 9–10% unpatched and a
7.5% production baseline. Details: cdb_tqs `docs/GRAPHITI.md` §4/§5/§7.

Validation of `bik/0.31.2` (2026-11-26 to 2026-12-04, cdb_tqs#2884): `pytest
tests/utils/` 330 passed; acceptance with the graph extraction bench of cdb_tqs
instead of the 25-doc curve: full runs on 160 synthetic documents measured
against an expected graph and on a 23-document customer corpus, with
gpt-6.1-terra / gpt-6-luna. No measurable quality difference to `bik/0.29.2`;
judged facts 95 to 100 % in the source, none unsupported. Details: cdb_tqs
`docs/GRAPHITI.md` §5.

## Upgrade runbook (new upstream release X.Y.Z)

1. `git checkout -b bik/X.Y.Z vX.Y.Z`
2. Cherry-pick the patch set; drop patches upstream has absorbed
3. `pytest tests/utils/` (needs `falkordb` and `kuzu`) + run the cdb_tqs bench
   `graph_extraction` as acceptance test (cdb_tqs `docs/GRAPHITI.md` §5: full
   run against the expected graph, judge sample)
4. Tag `vX.Y.Z-bik.1`, re-pin cdb_tqs (`requirements*.in`, then
   `dev_scripts/lock-deps.sh`)
5. Move `bik/main` to the new line. It is never a fast-forward, because every
   line starts at another upstream tag: build `bik/X.Y.Z` plus the commits
   that exist only on `bik/main` (`git log bik/<old>..bik/main`, the sync
   workflow), then replace the branch. Without a force push: rename the old
   `bik/main` through the API (`POST /repos/BIK-GmbH/graphiti/branches/bik%2Fmain/rename`),
   push the new commits under a temporary name, create `refs/heads/bik/main`
   at that commit through the API, set the default branch back to `bik/main`,
   delete the renamed and the temporary branch. A plain push of `bik/main`
   right after the rename is rejected, because the old name still redirects.
6. Update the section "Current patch set" above

## Workflows in this fork

- `sync-upstream.yml` exists only on `bik/main` (scheduled workflows run from
  the default branch). Monthly it fast-forwards `main` to getzep/graphiti
  `main`, refreshes `automated/upstream-sync` and opens a PR against `bik/main`
  as a notice that upstream moved. That PR is never merged: a new upstream
  release becomes a new patch line (runbook above). Pushing upstream's history
  changes workflow files, so the job needs the repo secret
  `UPSTREAM_SYNC_TOKEN` (fine-grained PAT with Contents, Pull requests and
  **Workflows** write); with the default token the push is refused.
- The upstream workflows are part of every line and therefore active here too.
  The ones triggered by a tag `v*.*.*` (`Release to PyPI`, `Release Server
  Container`) start on every `v<version>-bik.N` tag and fail for lack of
  credentials. They should be disabled in the repository settings; a fork must
  never publish.
