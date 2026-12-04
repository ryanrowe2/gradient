# Gradient — application and evidence contract

Local proposed publication; not merged or remotely certified. Original protected baseline `62410bdf35133cac93c2eebb9ddce14725a30c05`; original scientific execution `bc5bb830ebbc33a42bac24f56e28b94310cb6842`; scientific run [43321505201](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/43321505201), artifact 13992320674 (original archive SHA-256 `ee176d68ad96370aef24899dfebb4d07ba67e9d04005d209b7c89a973cb95cd3`). The original artifact expires December 12, 2026; the complete private archive is preserved in the handoff. Five original numerical members are retained byte-for-byte; original example figures are not newly redistributed. The source fingerprint is `d64ede604aee6e9568d4d28beb2b087e59d7ea677dc34a6d18eaaf8ab69f7ff3`. This does not authenticate the dataset identity. The full original academic report and source package are unchanged. The original README is archived verbatim.

## Interface and API

| Route | Operation |
|---|---|
| GET `/` | Workspace with overview, inference, synthetic optimization and provenance views |
| GET `/api/v1/experiments` | Both validated configurations and metrics |
| GET `/api/v1/experiments/{id}` | All exact recorded iterations and objective values |
| GET `/api/v1/experiments/{id}/weights` | Signed coefficient field and optional bias |
| POST `/api/v1/predict` | Fixed model and 784 integer pixels; existing NumPy score/predict with model-specific preprocessing and tie behavior |
| POST `/api/v1/lab/trace` | Three real traces, 31×31 objective grid, bounded step and update count |
| GET `/api/v1/evidence` | Run, commit and evidence hashes and scientific boundaries |

Startup fails closed if fixed member hashes or source fingerprint differ; read-only arrays are cached. Requests use an 8 KiB maximum body, exact fields, strict integer pixel domain, duplicate-key and nonfinite rejection, strict raw local authority and port validation, bounded request targets and headers, exact origin checking, no CORS, fixed static routes and strict CSP. No remote acquisition, arbitrary upload, path parameter for filesystem access, database, persistence, accounts or external hosting. This is a local laboratory, not an internet-facing multi-user service. The draw canvas crops the drawing and fits it into a 20-pixel box centered in a 28×28 raster. Presets are synthetic strokes; their predictions are actual model outputs, not claims about measured MNIST accuracy. Synthetic traces call `optimize` one step at a time and match a single full call exactly on the tested fixture. The geometry field uses the original logistic objective. No unobserved real-MNIST optimizer comparison is claimed.

## Certification gates

- Local original offline suite: 294 passed, 1 network test deselected in Python 3.13.5; 1380/1614 statements covered (85.50%). Candidate original offline suite: 294 passed, one network test deselected; 1389/1614 statements covered (86.06%). The actual local application test suite and live HTTP integration evidence are in the handoff.
- Verify exact package/script/pyproject and academic PDF bytes against baseline; retain all original tests and the 80% coverage threshold. Verify the tracked manifest before release generation and require no manifest change by the builder.
- Run application test suite and browser harness in an enabled Chromium environment. Capture actual overview, inference, optimization and mobile PNGs; inspect readability, runtime errors, CSP, screenshots and hashes before adding them to README and release manifest. Local Chromium navigation was blocked by administrator policy (ERR_BLOCKED_BY_ADMINISTRATOR); no screenshot is claimed. The README includes a genuine research figure generated from the recovered numeric arrays (`python -m app.render_evidence --output /tmp/gradient-research-preview.png`), not a browser screenshot.
- Format and lint the candidate with actual Ruff; create an exact transitive application dependency lock, verify fresh offline installation, and audit installed dependencies. Genuine Ruff 0.17.5 was recovered from the original hash-verified reference artifact; full repository lint and formatting pass. New app cases exercise strict authority, duplicate header and origin handling, request target and header bounds. The local package index did not return patched wheels or pip-audit; the secure-resolution CI procedure remains unexecuted. Existing reference research lock remains unchanged.
- Use protected publication only after explicit approval. Validate all original CI jobs, application tests, browser checks, security audit, release checksums and final diff. Review and explicitly approve the [curated numerical evidence notice](gradient-evidence-rights.md) before publishing the curated numeric files. No changes to GitHub occurred during local implementation.
