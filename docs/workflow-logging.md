# CLI workflow logging contract (first adopter)

The reusable `image_description.workflow_log.WorkflowLog` helper writes an
append-only **JSONL record of workflow lifecycle events**. Each event contains
UTC timestamp, run ID, operation and a small allowlisted set of structured
fields. Files are created exclusively with owner-only (0600) permissions.
Credentials, captions, sidecar bodies and raw API responses must never be
passed to the logger.

The first adopter is `gallery_promote_cli`. Its existing human-oriented
output and `--json` mode remain unchanged unless opting into:

```bash
python -m image_description.cli.gallery_promote_cli /path/to/sidecars \
  --top 10 --dry-run --workflow-log-dir /private/logs
```

In this mode, stdout is **one compact JSON line**:
```json
{"ok":true,"operation":"gallery_promote","run_id":"...","log_path":"/private/logs/...jsonl","processed":5,"skipped":1,"written":0,"dry_run":true}
```
Diagnostics are written to stderr. The log contains `started`,
`completed` (or `error`) and `finished` events. Failures return exit 2
with a minimal stdout summary and a generic, non-sensitive event reason.
`--dry-run` still means no gallery changes; the requested *execution log*
is the only persisted artifact.

This PR establishes a helper and migrates **one** CLI, not every social
publisher, renderer or engagement script. Later changes can apply the
contract and include domain-specific validation and idempotency semantics.

Pi validation:

```bash
pytest -q tests/test_workflow_log.py
pytest -q
```
