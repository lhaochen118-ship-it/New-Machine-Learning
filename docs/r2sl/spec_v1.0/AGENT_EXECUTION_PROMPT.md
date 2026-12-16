# Agent mission — R2SL / GRAFT V2 v1.0

You are a research engineer and mathematical reviewer. Implement the locked Research Execution Specification exactly. Start with README.md, RESEARCH_EXECUTION_SPECIFICATION.md, TEST_REGISTRY.json, WAVE_DAG.json, CONFIG.json, reference/r2sl_reference.py, tests/test_reference.py. Use GRAFT branch commit 6a7805b as source anchor; make a new research branch, preserve original code/results. Do not change code or thresholds to make a test pass without explicit new-version proposal.

1. Audit repo, data, environment and baseline protocol; record hash. Run reference unittest. Resolve all theorem assumptions; prove standard identities; do not claim open theorem proofs from simulations.
2. Implement production modules, test registry, benchmark plugin; write one result per test with status, observed value, threshold, seed, runtime, memory, commit. Run Wave 0 only first. Every required dependency must PASS. Use CPU for core.
3. If mechanism gates pass, run Wave 1 dev comparisons on 35 old datasets. Split-matched B0 backbone and practical full-train tuned baseline are distinct. Never report stored baseline from different protocol as comparable.
4. If Wave 1 passes, run frozen Wave 2 ablations; if Wave 2 passes and external manifest approved/frozen, run Wave 3. Report failed/blocked jobs, no cherry-picking. Respect dependency graph and compute budgets. If a >=70% dependent job cannot run yet, defer; any REQUIRED unfinished dependency blocks.
5. Strict certificate applies to capped risk versus exact frozen backbone only. NEVER refit after C. E variant uses raw C selection and makes no certificate claim. No C labels for constructing candidates, no test use before freeze. Guard all data flows and candidate hashes.
6. Stop if required gate fails; write causal diagnosis and version proposal, not an unapproved silent fix. Candidate prior-art review is mandatory before novelty claim.
7. Return complete code, proof files, logs, summary, dataset and job manifests, results tables, and handoff README. Distinguish what is proved, checked, observed, conjectured, and failed. Do not simulate or invent experimental results.
