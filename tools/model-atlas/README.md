# CIRM interactive atlas frontend

From this directory:

```powershell
npm.cmd ci
npm.cmd run build
npm.cmd run test:ui
```

The UI test requires the root `START_MODEL_ATLAS.cmd` service on port 8876 and locally installed Edge. The production bundle includes all fonts and libraries; no external network requests are required at runtime.

- `src.jsx`: graph views, tensor labels, loss inspector, source navigation and export.
- `style.css`: desktop and mobile layout.
- `adapter-baseline.json`: reviewed Python AST/config contract. Do not auto-accept new semantics.
- `test-ui.mjs`: browser regression checks and export XML verification.
- `../../scripts/build_model_atlas.py`: executable CPU structure/gradient probe.
- `../../scripts/serve_model_atlas.py`: source watcher and local HTTP API.

Full operating guide: [INTERACTIVE_GUIDE.md](../../docs/architecture/INTERACTIVE_GUIDE.md).
