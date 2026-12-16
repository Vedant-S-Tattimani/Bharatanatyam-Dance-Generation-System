# Nritya prototype feature and demo review

## What the prototype does

Upload an audio recording or a video soundtrack, choose a tala cycle, and generate a playable Bharatanatyam routine. Nritya estimates the beat grid, tempo, percussive onsets and accents, section changes, and an intensity/mood proxy. It uses those cues to select recorded adavu excerpts, re-time them, and blend the joins; the browser drives the dancer from the soundtrack clock.

This is **audio-conditioned choreography composition**, not a model that invents wholly new steps. Tala is selected, nadai and mood are estimates, and an aligned footfall is not proof of artistic correctness. Existing local learned refiners are optional; the public source release does not package experimental checkpoints, training data, original recordings, or a replacement dancer.

## Feature register

| Priority | Feature | State |
| --- | --- | --- |
| P0 | Upload music or use a video soundtrack without retaining its original video frames | Available for supported audio/video formats; render with synchronized playback |
| P0 | Beat, tempo, percussion, sections, and intensity analysis | Available. The Recording and Engine tabs separate selected tala from estimated rhythm and explain how local percussion affects movement choices |
| P0 | Beat-conditioned adavu selection and tempo retiming | Available. Local onset density and accents influence the candidate score; rhythmic cues do not overrule strike fit and transition quality |
| P0 | Correct a misplaced beat grid without another upload | Implemented. Under Recording, use a paused playhead or a measured ±50 ms nudge and regenerate a new session from retained analysis and audio. The previous take stays in History |
| P0 | Inspect the movement rationale and jump to the selected phrase | Implemented in Engine. See local pattern, timing and costs, then jump to the associated time |
| P0 | Hand readability, expression and camera | Live hand recovery starts from the displayed pose; long gaps relax, extreme sideways finger bends are limited, and eye confidence drops during a blink. The optional 75-bone dancer also has a hands-and-expression view that widens to keep gestures visible |
| P0 | Clearer joins and less repetitive demo choreography | Reduced long-range reuse of identical excerpts without forbidding useful motifs. Larger body gaps get a short transition; vertical input is smoothed without converting an airborne measurement to a plant |
| P1 | Waveform, replay, footage/landmarks inspection, session history, playback controls and browser stage exports | Available; stage recording depends on local WebGL and codec support |
| P1 | Teacher review of mudras, abhinaya, weight transfer, and final pose | Next. Collect labeled review examples and verify before claiming quality. Preserve dance-family/style distinction and show confidence rather than forcing a label |
| P1 | Independently verified tala, tempo corrections, and held-out song benchmarks | Next. Needs timed references from a musician or dance teacher; the score against an estimated grid is internal evidence, not ground truth |
| P1 | More visual fidelity and clothing deformation | Next. Needs a dedicated character pass and full-body movement/costume evidence; not a playback toggle |
| P1 | Longer and more diverse sequences and purposeful endings | Next. Broader cleared excerpts and ending transitions would better handle long songs, changing rhythm, and held poses |
| P2 | Learned music-to-motion that invents appropriate movements | Research gate. Needs permitted synchronized audio, full-body motion, hands and face across multiple dancers/songs, plus a held-out dancer/song evaluation; still-image classification and the local movement pilot are not substitutes |
| P2 | Live music/microphone mode, hosted sessions, and production privacy/scaling | Backlog. Upload playback is available; real-time inference and an authenticated, isolated hosted environment are not represented by this desktop prototype |

## Before/after: one fresh upload of the 30-second bundled demo

These are observations for this input, not a pass/fail verdict for any arbitrary song. Times are approximate positions in the song.

| Time in original demo | Observed issue | Outcome |
| --- | --- | --- |
| 0:03.10, 0:17.35, 0:26.60 | Close-up cut out a wrist or fingertips | The adaptive camera kept both hands in view in these examples on a replay of the identical generated routine. At 293 sampled times, silhouette contact with a side edge went from 215 to 0. This is a crop check, not an anatomy score |
| 0:09.50, 0:13.80, 0:15.90, 0:22.80 | Some wrists/fingers read as pinched or bent sideways | Added joint limits and stable transitions through tracking loss. Hand joins improved at the median; the worst measured hand join on the new plan was still larger, and mudra correctness is not certified |
| 0:11.70, 0:15.86, 0:18.13, 0:21.83 | Body and vertical foot/jump signals could jump abruptly at joins | Median body jump decreased from 0.0265 to 0.0180 torso units; median hand jump from 0.0380 to 0.0188. Largest changes at the join in the left and right vertical foot signals decreased from 0.2001/0.1567 to 0.0690/0.0255. These are planned frame metrics, not an independent motion-capture accuracy score |
| 0:18.13, 0:21.83, 0:26.66 | Reused the exact earlier recordings from 0:00.12, 0:02.62 and 0:07.50 | The updated run used eight distinct excerpts for eight phrases, versus five originally |
| 0:05.40, 0:07.50, 0:24.00, 0:26.60 | Some steps can look light or floating | Splice smoothing helps discontinuities; a dancer still needs to verify intended airborne vs. grounded passages and detailed foot placement |
| 0:08.30, 0:15.90, 0:24.00, 0:27.60 | Eyes/expressions and the costume can read more static or stylized than the dance | Gaze no longer follows a fully closed eyelid signal. Full human expressiveness and natural cloth remain open |
| Approximately 0:29.5–0:30.0 | The recording ends without a dedicated closing pose | Still needs an authored or teacher-validated finishing phrase. The app does not claim an authentic closing gesture |
| Throughout | There isn't an independently verified beat grid for this demo | The UI labels it estimated. The new alignment control lets the operator revise it without changing the original audio |

The demo was generated and recorded through the actual Windows Chrome Studio. Two original 21-second QA soundtracks both read **112.35 BPM**, yet the softer vs. percussion-enriched file yielded **74 vs. 138 detected onsets** and different planned excerpts, starting with Nattadavu vs. Kudithu Mettu. Both drove the 3D dancer while the audio advanced. This shows the planner responds to more than the BPM; it does not validate choreography on every song.

## Run and package

- Frontend: use the existing package scripts for type checking, linting, unit tests, and production build.
- Backend: run the existing pytest suite. The beat-alignment route preserves the original session and recording, changes only the estimated grid, and saves a new report and animation locally.
- The normal checkout uses the bundled default dancer. The optional 75-bone model is **not** in this branch; see the [preview setup](nritya-bhairavi-evaluation.md) for authorized local asset opt-in and the safe fallback. The normal checkout also does not ship the optional local dance catalogue, weights, or audio fixture; see the root README for data setup.
- Raw demo video comparisons and any permission documents stay private. The feature register contains no recordings, screenshots, or training data.


## Verification of this source release

- TypeScript checks, lint, 86 frontend tests and 63 backend tests passed in the isolated source checkout. The normal and opt-in frontend production builds passed.
- Windows Chrome used a fresh uploaded soundtrack with the optional asset absent. The missing optional GLB returned 404 as expected and the already bundled dancer rendered in 3D. With an authorized private asset installed only in the local build output, a second fresh browser session loaded the optional dancer and played the bundled demo.
- In both configurations, Studio created a distinct session at +50 ms. The first beat moved by 50 ms and the previous session, the audio onsets, the planner settings and the exact audio bytes were unchanged. Jumping from the Engine phrase explanation sought the corresponding point, and playback advanced from it.
- Separate control of the cycle's first beat (sam), without shifting all beats, is planned; the existing generation setting/backend capability is not exposed as a new Studio realignment feature here.
