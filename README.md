# Bharatanatyam Dance Generation System (Nritya)

Nritya is a runnable research prototype that listens to uploaded music, estimates its pulse/tala/energy, and composes a Bharatanatyam animation from recorded adavu motion. FastAPI exposes the JSON API and serves the built React/Vite frontend. The browser stage uses Three.js to retarget recorded landmarks to the dancer.

> **Status:** Local research prototype. Uploaded songs drive the 3D dancer from recorded landmarks, with a 2D fallback. Motion Check compares the source landmarks with the animated rig at the same playback time. The character and transitions are approximate; musical and artistic accuracy remain unverified.

## What works today

- Upload an audio file in Studio or use the optional local demo excerpt. The API also accepts supported video files.
- Detect tempo, beats, sam/tala position, an energy contour, and a transparent intensity heuristic (`calm` / `flowing` / `bright` / `driving`). This is **not** an emotion classifier.
- Plan beat-locked 8-beat phrases from the local adavu catalogue, with a small energy-aware bias toward vigorous or lyrical units.
- Watch the rigged 3D dancer follow recorded `pose_world` landmarks in sync with the source audio. If the local rig is missing or fails to load, the procedural Canvas mannequin remains available as a 2D pose preview. Genuine hand landmarks are not synthesized.
- Optionally rank phrases with a locally trained mudra classifier that reads those same detected landmarks. It is a bounded hand-shape prior, not an expert choreography generator.
- Optionally rank phrase joins with a locally trained, source-held-out prior over recorded boundary-window motion. It is a bounded join-ordering cost, not expert choreography supervision, and it never synthesizes frames or hands.
- Open **Motion check** on a generated 3D session to compare its recorded landmarks and replay the current phrase. Missing hand landmarks stay missing in the companion view. The experimental 75-joint character is for prepared clips and validation poses, not live uploaded songs.
- Inspect beats, energy, phrase timeline, mudra-prior status, recorded-join-prior status, and quality metrics; download the full choreography JSON.
- Record the browser’s 3D stage with retained source audio and download the video in a format supported by the browser (for example, WebM in Chrome). The separate server-rendered preview is not a capture of the 3D stage.
- Reload recent jobs; older JSON-only jobs are shown without a broken audio source or disabled-by-context export.

The dancer is assembled from retrieved and time-warped recorded adavu segments. It is **not** produced by a trained dance diffusion model, and no paired music-to-expert-Bharatanatyam choreography corpus was found. The trained model only selects among real recorded hand shapes.

## Project layout

- `backend/` — FastAPI app, audio analysis, catalogue builder, choreography planner, motion preview renderer, and tests.
- `frontend/` — React, TypeScript, Vite, and Three.js. Editable UI in `src/`; production build in `dist/`; local artwork and fonts in `public/`. Old no-build assets in `assets/` remain for historical tooling.
- `scripts/` — Inventory, catalogue build, extraction, beat diagnostics, scoring, render helpers, licensed Hugging Face download, mudra training, catalogue annotation, recorded-join-prior training, and deterministic renderer validation.
- `data/imported_models/bharathanatyam-dancer/derived/` — Local-only static GLB, 4×4 transparent turntable atlas, auto-rigged skinned GLB, and retarget manifest derived from the supplied FBX. Gitignored.
- `data/` — Local dataset, MediaPipe models, extracted motion, catalogue, boundary summaries, jobs, annotations, sample audio, imported model source, and scratch reports. Gitignored.
- `models/` — Locally trained mudra classifier and recorded-join prior with metadata. Generated files are gitignored and reproducible from `scripts/`.
- `docs/` — Inventory report, API contract notes, and progress/decision log.
- `backend/requirements-phase0.txt` — Minimal inventory/test dependencies.
- `backend/requirements-phase1.txt` — Full runtime dependencies (FastAPI, librosa, Demucs, MediaPipe, PyTorch, pytest, etc.).

### Frontend design

The [Ruri](https://ruri.framer.media/) reference informed the bold condensed type, paper-and-ink palette, numbered panels, and editorial layouts. Nritya uses its own dance content and local assets. Anton and Manrope are self-hosted with their font licenses. See the [review and verification notes](docs/nritya-ruri-motion-audit.md).

## Setup

1. Ensure Python 3.12+ and `ffmpeg` / `ffprobe` are installed and on `PATH`.
2. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend\requirements-phase1.txt
   ```
   For inventory-only work, `backend\requirements-phase0.txt` is sufficient.
3. Copy `.env.example` to `.env` if needed, and keep `.env` out of git.
4. Download the dataset locally into `data/adavus/` (gitignored):
   ```powershell
   hf download vibhuti16/bharatnatyam_adavus --repo-type dataset --revision 2c4f81e260114f9015215c0f13188225c8533ca9 --local-dir data/adavus
   ```
   If the `hf` CLI is unavailable, use `huggingface_hub.snapshot_download` with `repo_type="dataset"` and the same revision.
5. Download the two official MediaPipe `.task` models into `data/models/mediapipe/` (gitignored):
   - Pose: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task`
   - Hand: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`

   ```powershell
   New-Item -ItemType Directory -Force -Path "data/models/mediapipe" | Out-Null
   curl.exe -sSL -o "data/models/mediapipe/pose_landmarker_full.task" "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
   curl.exe -sSL -o "data/models/mediapipe/hand_landmarker.task" "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
   ```
6. Run the inventory before checks that read `docs/inventory_report.json`, then build the catalogue:
   ```powershell
   python scripts\inventory.py --data-dir "data/adavus" --overrides "scripts/mapping_overrides.json" --output "docs/inventory_report.json"
   python scripts\build_catalogue.py --out "data/catalogue/catalogue.json"
   pytest backend\tests -q
   ```
   The current local catalogue contains `459` units: `317` confirmed and `142` unconfirmed `ThaThaiThamAdavu`. The unconfirmed family is opt-in in the UI/API.
7. Optional: download the MIT-licensed mudra dataset, train the bounded hand-shape prior, and annotate the catalogue. All artifacts stay under gitignored `data/` and `models/` on `D:`.
   ```powershell
   .venv\Scripts\python.exe scripts\download_hf_datasets.py --only mudra
   .venv\Scripts\python.exe scripts\train_mudra_landmark_model.py --max-per-class 180
   .venv\Scripts\python.exe scripts\annotate_catalogue_mudras.py
   ```
   If these mudra files are absent, generation still works and `mudra_planning.enabled` is `false`; `/api/model-info` reports the missing artifacts.
8. Train the bounded recorded-join prior from the local catalogue and motion JSONs:
   ```powershell
   .venv\Scripts\python.exe scripts\train_transition_prior.py
   ```
   It writes `models/transition_prior.joblib`, `models/transition_prior.json`, and gitignored `data/catalogue/transition_features.json`. If any are absent, generation still works and `transition_planning.enabled` is `false`.
9. Optional: if the supplied FBX-derived assets are present in `data/imported_models/bharathanatyam-dancer/derived/`, the server exposes `/api/reference-model`, `/api/reference-model/atlas`, and `/api/reference-model/glb`. The studio loads the locally auto-rigged 3D dancer by default and shows the labelled static frame-0 inset. The source FBX has no armature, actions, or textures; the rig was added locally with `data/scratch/blender_autorig_fbx.py`, has approximate skin weights, and may visibly distort. See `data/scratch/fbx_conversion_report.md`. Missing or unloadable rig assets fall back to the procedural 2D mannequin.
10. Build the React frontend, then run FastAPI from the repository root:
   ```powershell
   Push-Location frontend
   npm ci
   npm run build
   Pop-Location
   .venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
   ```
11. Open <http://127.0.0.1:8000/>. The API docs are at <http://127.0.0.1:8000/docs>.

For frontend development, keep FastAPI on port 8000 and run `npm run dev -- --host 127.0.0.1` from `frontend/`. Use the local URL Vite prints. Do not expose this local research API publicly without a deployment review.

### Demo clip

`GET /api/demo-info` reports whether `data/samples/demo.mp3` is present. The UI fetches that file through `GET /api/demo-audio` and uploads it as a real multipart file named `demo.mp3`; its stem is auto-excluded from retrieval so the planner cannot reuse its own source adavu motion. This excerpt is local-only and gitignored, so a fresh clone may need to supply its own file or simply use an upload.

## Using the website

1. In **Choose your music**, drop/choose an audio or video file, or click **Use the 30-second demo**.
2. In **Shape the rhythm**, choose tala, tempo interpretation, sam index, offset, frame rate, seed, percussion separation, unconfirmed adavus, and adavu filters.
3. Click **Generate choreography**. Progress steps report upload, analysis, planning, and frame preparation.
4. Use the transport bar to play, pause, seek, change speed, or loop. The stage follows `audio.currentTime`.
5. The locally auto-rigged 3D dancer is the default stage when its local assets are present; the **3D dancer · recorded poses** badge confirms it is active. If loading fails or assets are missing, the stage reports **3D unavailable · 2D pose preview**. When the atlas is available, **Source sculpt · static** toggles the labelled FBX inset; it never changes the generated choreography.
6. Review **Overview**, **Rhythm**, **Quality**, and **Phrase timeline** tabs. **Download JSON** downloads the full job; **Export MP4** renders and opens the result in a modal.

If a saved job has no retained source media, its subtitle reads `JSON only (no retained audio)`, its audio source is `null`, and MP4 export is disabled.

## API summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status, CUDA/GPU, catalogue summary, frontend and demo availability |
| `GET` | `/api/catalogue` | Catalogue summary; `include_units`, `include_unconfirmed` |
| `POST` | `/api/catalogue/rebuild` | Rebuild the catalogue from local extracted motion (localhost or `X-Admin-Token` when `NRITYA_ADMIN_TOKEN` is set) |
| `POST` | `/api/choreography/generate` | Upload media and generate a saved choreography job |
| `GET` | `/api/choreography/{job_id}` | Full saved job, including `audio_analysis`, `affect`, `affect_timeline`, frames, and `source_available` |
| `GET` | `/api/jobs` | Recent jobs, newest first, with `source_available` |
| `GET` | `/api/model-info` | Mudra and recorded-join prior availability, metadata, held-out metrics, and annotation coverage |
| `GET` | `/api/reference-model` | FBX atlas metadata plus `rigged` / `rig` manifest (`available: false` when artifacts are absent) |
| `GET` | `/api/reference-model/atlas` | Transparent 4×4 turntable atlas PNG bytes (`404` when absent) |
| `GET` | `/api/reference-model/glb` | Auto-rigged skinned GLB bytes (`404` when absent) |
| `GET` | `/api/demo-info` | Demo excerpt metadata and availability |
| `GET` | `/api/demo-audio` | Demo MP3 bytes |
| `POST` | `/api/choreography/{job_id}/render` | Render retained media to MP4 (`max_seconds` defaults to `0` = full duration; `width`, `height`) |
| `GET` | `/api/media/{job_id}/source` | Retained uploaded source media |
| `GET` | `/api/media/{job_id}/preview.mp4` | Rendered MP4 |
| `GET` | `/` | Static browser studio |
| `GET` | `/docs` | FastAPI OpenAPI UI |

`POST /api/choreography/generate` returns a compact response (job metadata, metrics, `mudra_planning`, `transition_planning`, timeline events, and frames); timeline events carry `mudra_labels`, `mudra_confidence`, and `transition_score`. Callers fetch `GET /api/choreography/{job_id}` for `audio_analysis` and affect fields. `source_available` and MP4 export depend on `data/jobs/{job_id}/source.*` being retained. Full field details are in [`docs/api_changes.md`](docs/api_changes.md).

## Verification evidence

Observed in this workspace after the final implementation edits:

- Repository baseline: `main` at `66d9ccd` (tracking `origin/main`); this session's hand-depth, backend-hardening, redesign, test, and documentation changes are uncommitted.
- `node --check frontend/assets/app.js` and a module check of `frontend/assets/dancer3d.js` — passed, no output.
- `node scripts/validate_renderer.js` — `VERDICT: PASS · default 3D load, 44 fills, 86 strokes, 20 ellipses, 32 mannequin fills, 42 hand-landmark strokes, 0 atlas draws`; the validator also asserts the single stylesheet, no `portfolio.css` link, core stage/health IDs, local fonts, the accent token, and reduced-motion handling.
- Redesign contract audit: `98` unique IDs in `frontend/index.html` (`97` original IDs preserved, plus `hero-title` for `aria-labelledby`); all `85` `$()` hooks used by `assets/app.js` are present; `styles.css` has balanced braces and no duplicate IDs.
- `.venv\Scripts\python.exe -m pytest backend/tests -q` — `44 passed in 63.72s`, including the crop-to-frame hand-depth conversion, missing/present atlas, and rigged-GLB API cases.
- Hand-depth calibration on job `052b00766dd4` (adaptive scale `0.2376`): depth-clamp saturation `69.9% → 3.1%` (left) and `75.8% → 0.4%` (right); palm planarity `0.072 → 0.176` (left) and `0.076 → 0.197` (right); finger segment-length CV `0.316 → 0.258` (left) and `0.323 → 0.260` (right). Correctly extracted jobs evaluate to a scale near `1.0`, so depth is not double-damped. `X`/`Y` landmarks are untouched and no finger pose is invented.
- `GET http://127.0.0.1:8000/api/reference-model` — `200` with `available: true`, `frame_count: 16`, `grid: {"columns":4,"rows":4}`, `tile_size: 512`, and `rigged: true`; `/api/reference-model/atlas` and `/api/reference-model/glb` both returned `200` in the live browser (GLB `62,614,544` bytes, `7,972 ms`).
- Mudra training used `5040` images from `28` classes, produced a `(8810, 42)` feature matrix, and recorded held-out grouped-by-image metrics: accuracy `0.7026`, balanced accuracy `0.7046`, macro F1 `0.6947`, weighted F1 `0.6968`.
- Recorded-join training used `404` recorded adjacent joins and `990` hard negatives from `32` source clips, with a source-grouped split (`301/600` train, `103/206` held out) over `11` boundary-flow features. Held-out metrics: accuracy `0.9644`, balanced accuracy `0.9684`, ROC AUC `0.9962`, average precision `0.9930`, chance `0.3333`. The separately reported endpoint-distance baseline ROC AUC was `1.0`, which is why endpoint distance is excluded from model features.
- Catalogue annotation produced `459` annotated units with `25` distinct mudra labels from existing detected landmarks.
- Earlier browser flows (before the renderer swap) produced jobs `5d69ad64eda8` and `957346365ea9`, with JSON download and MP4 export in `16,660 ms`.
- The rewritten SPA was checked in live `1440×900` and `390×844` iframe viewports (not physical devices): both loaded with `motion-ready`, the reference button visible with text `Source sculpt · static`, and `aria-pressed` changing `true → false → true` on click. Desktop computed layout had a two-column `.studio-grid`, four-column `.how-grid`, visible `.topnav`, hidden `.menu-toggle`, and sticky process steps; mobile-width layout had single-column grids, hidden `.topnav`, visible `.menu-toggle`, and relative process steps. No console errors were observed.
- Default stage (live, this session): `http://127.0.0.1:8000/` reported `rigStatus: "3D dancer · recorded poses"`, mounted a WebGL canvas in `dancer3dMount`, fetched the rigged GLB by default, and logged no console errors.
- Hand-depth wiring (live, this session): loading a recent job passed a computed job-level `handDepthScale` (e.g. `0.3126`) to the rig for frames with genuine hands; before a job loads, the idle pose uses the per-frame fallback. `snapshot()` hand/index/thumb bone positions and quaternions were all finite, and no errors were logged.
- Redesigned studio (live, this session): Lighthouse reported **Accessibility 1.00, Best Practices 1.00, SEO 1.00** with zero failures. Iframe checks at `390×844`, `768×900`, `1024×768`, and `1440×900` found no horizontal overflow; the desktop layout showed two-column studio and four-column process grids, while widths `<=900px` hid the top nav and showed the menu toggle.
- Redesigned studio flow (live, this session): loaded job `816076067fce` from the recent list (BPM `99.4`, `29.4 s`, `7` phrases, `50` beat rows, `49` timeline rows); all four tabs switched, play changed the stage from `READY` to `PERFORMING`, audio advanced, the 3D badge read `3D dancer · recorded poses`, and no console errors were logged. A fresh demo generation completed in `14.6 s` as job `6b1c67eeca26` (`7` phrases, `99.4` BPM).
- Canvas fallback (live, this session): with the 3D module temporarily unavailable, the stage reported `3D unavailable · 2D pose preview`, mounted no WebGL canvas, and drew a fully lit warm Canvas stage (average RGB `24,16,13`; `97.3%` of sampled lit pixels warm). The module was restored byte-for-byte and the 3D stage returned with no console errors.
- Historical note: an earlier build kept the rig opt-in behind `?rig=1` because visible skin distortion was observed (`37.9%` of stage pixels changing by more than `12/255` between frames `0` and `90`). The current build loads the rig by default and keeps the 2D mannequin as the failure fallback; the distortion caveat still applies.

## Accuracy and licensing caveats

- There are `0` human-verified beat or foot-strike labels. Small nearest-beat errors do **not** prove musical accuracy; see [`docs/progress.md`](docs/progress.md).
- `affect` and `energy_curve` are additive heuristics over RMS loudness, onset density, and tempo. They are documented as heuristics in the API response (`basis`).
- The catalogue's quality rules are `PROVISIONAL`; `ThaThaiThamAdavu` is unconfirmed and disabled by default.
- No paired music-to-expert Bharatanatyam choreography dataset was found. The mudra model is a hand-shape prior and the recorded-join model is a join-ordering prior over local motion; neither guarantees "the right choreography for every song" and no held-out choreography correctness claim is made.
- Recorded-join metrics measure separation of recorded adjacency from hard negatives, not aesthetic or cultural correctness. The model excludes endpoint pose distance because recorded adjacent units share a frame; it does not synthesize poses or hand landmarks.
- The supplied dancer FBX is a static, textureless sculpt with no armature, weights, actions, or keyframes. The locally auto-rigged GLB follows recorded body/wrist directions, but its bone heat/nearest-segment weights are approximate, its bind pose is not a neutral T-pose, and finger poses are not synthesized. The live studio uses this 3D model by default when available; backend MP4 export still uses the existing 2D renderer. The atlas is a 16-angle camera turntable of one pose, not Bharatanatyam motion. The source archive did not include a license or attribution file, so all FBX-derived files remain local and gitignored.
- Dataset: [`vibhuti16/bharatnatyam_adavus`](https://huggingface.co/datasets/vibhuti16/bharatnatyam_adavus), CC BY-NC-ND 4.0, non-commercial research use only. Media, motion, jobs, and exports remain local.
- Mudra training dataset: [`Samarth0710/bharatanatyam-mudra-dataset`](https://huggingface.co/datasets/Samarth0710/bharatanatyam-mudra-dataset), MIT, pinned at `b3df2f983ef58d25e72d6191d1c4bddbbbbe96ab`. See [`CREDITS.md`](CREDITS.md).

## Deployment / security posture

- This is a local research studio, not a hardened public service. Bind it to loopback for personal use.
- `POST /api/catalogue/rebuild` is restricted to loopback clients unless `NRITYA_ADMIN_TOKEN` is set; when set, `X-Admin-Token` must match.
- CORS defaults to `http://127.0.0.1:8000` and `http://localhost:8000`; override with `NRITYA_CORS_ORIGINS`.
- Job IDs are validated against `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`, uploads are size-capped, and writes use atomic JSON replacement.
- `POST /api/choreography/generate` and `POST /api/choreography/{job_id}/render` currently have **no authentication or rate limiting**, and saved jobs/sources are **not auto-pruned**. Add your own gateway/auth and a retention policy before exposing them beyond localhost.

## Reference-inspired dancer preview

See the [Bhairavi preview and evaluation](docs/nritya-bhairavi-evaluation.md)
for the optional local dancer export, video soundtrack uploads, the static
mudra experiment, and what a real choreography dataset must include.

## Prototype features and demo review

See the [feature register and before/after demo audit](docs/nritya-prototype-feature-register.md) for audio-conditioned planning, manual beat correction, and the next priorities.
