# Nritya frontend and live-motion review

## What the upload path does

An uploaded recording goes from the React Studio to FastAPI, audio analysis, catalogue retrieval, phrase scheduling and time warping. The result is a timestamped landmark stream. The browser pairs that stream with the retained recording and retargets the recorded landmarks to the legacy dancer. A 2D landmark view stays available if WebGL cannot load. The prepared-clip 75-joint character and the local V3 character study are separate experiments, not substitutes for the uploaded-song renderer. This is retrieval and retiming, not a system that synthesizes new expert choreography.

## Prioritized findings and responses

| Priority | Finding | Response |
| --- | --- | --- |
| 1 · Motion | In a compatibility test starting from the demo pose at 1.65 seconds, an explicit null height pinned a lifted foot; the measured height and omitted-height fallback did not. Short backward seeks and held timestamps also needed distinct handling. | Preserve measured zero, use a conservative estimate for missing heights, only display a landing mark when the height crossing is observed, and reset the renderer on intentional seeks. |
| 2 · Character | The live renderer cannot directly consume the prepared character's joint tracks. The local V3 experiment also documented deformation limitations and no validated adapter for uploaded songs. | Keep the tested legacy upload path. Reduce excessive skin and eye highlights without replacing the current model or changing motion source. |
| 3 · Session integrity | The previous generation path wrote its job and summary after the cleanup boundary. Storage failure could leave a recording or a job visible to History. | Publish the primary job record last. Roll back the new job's files on failure and leave existing recordings intact. Tests simulate failure at both save steps. |
| 4 · Evidence | The 29.4-second demo generated 8 phrases at 30 fps. In a 400-foot-sample runtime check, the 78 comparable stable-pin steps had at most 1 mm of horizontal ankle movement. These are useful checks on the current solver, not validation against human motion. | Use the same fixture to detect regressions. Keep automatic beat estimates distinct from verified musical accuracy. |
| 5 · Deployment | This is a local research studio. Performer rights, expert-reviewed motion, and the controls needed for a public multi-user service are outside these checks. | Keep the API local. Do not publish recordings, generated dataset derivatives, local checkpoints, model weights, or test assets with the source branch. |

## What to try

1. Open Studio and upload a song or choose **Use demo** if a local demo is installed.
2. Generate the performance and start playback.
3. Turn on **Motion check**. Compare the recorded landmarks with the 3D dancer on the same frame, then use **Replay this phrase** to revisit the current step.
4. The live video recorder still captures the 3D stage and source audio; Motion Check's companion canvas is not baked into the video.

## Verification commands

- Frontend: `npm run typecheck`, `npm run lint`, `npm test`, `npm run build` in `frontend/`.
- Backend: `python -m pytest backend/tests -q` using the project's virtual environment.
- Browser checks should exercise the built FastAPI frontend with the project's local catalogue and a permitted demo. Verify responsive routes with and without WebGL, replay, video recording, and saved-session reload.

The next step toward a lifelike character is practitioner-reviewed references and a tested landmark-to-joint adapter with deformation and contact comparisons. A more detailed mesh alone does not establish believable dance.
