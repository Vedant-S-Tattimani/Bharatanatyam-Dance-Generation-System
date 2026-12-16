# Bhairavi-inspired Nritya preview: evidence and training gates

This is a research preview on the existing app. It is not a reconstruction of
a performer, a generated choreography model, or a professional-quality sign-off.
The [reference performance](https://www.youtube.com/watch?v=XOKctooOlHI) informed
costume and staging only, not training data or retargeting source. The previous
Blender file and stable Studio build remained intact.

## What was actually built

- A versioned 75-bone Blender dancer, with crimson and bronze, a skinned
  pleated fan, and original ornaments. v05 adds skinned upper and lower
  eyelids, independent blink and brow targets, less exaggerated eye highlights,
  and neutral default morph weights. The same skinning contract reaches Three.js.
- Actual captured data drives each hand separately. A collapsed palm or
  implausible finger segment is rejected; the hand holds briefly and releases
  rather than snapping. Brow, eyelid, gaze, and jaw are driven by validated
  capture data and taper to neutral when genuine tracking is absent. The app
  does not invent a semantic expression for a song or claim a guessed gesture.
- MP4, MOV, WebM and MKV feed the first audio stream to the existing planner.
  The uploaded video is temporary; the player source is a mono WAV derived
  from the soundtrack. Existing audio-only uploads retain their original audio.
  There is no video-to-motion imitation mode here.
- An original five-second Blender rehearsal uses a planted stance and
  independently animated hands, head and face. It probes the rig, not the
  artistic truth of an adavu. The file contains no external captured
  performance and is never used to learn music-to-dance mappings.

## Local verification

1. A fresh local MP4 with ordinary project demo audio produced eight
   recorded phrases over about 29.4 seconds. The 3D model changed poses while
   the soundtrack played. The stored source was only a playable WAV. Making
   just the new asset unavailable showed the explicit older rig fallback,
   with the soundtrack still playing.
2. A different 88 BPM synthetic WAV upload produced four recorded phrases
   over about 21.1 seconds and retained its exact original audio. In this
   short check, both hands and face could be driven, but some tracking updates
   were missing. Observed updates measure available inputs, not how correct
   any hand pose looks.
3. For the separate Blender rehearsal the rig held its planted ankle points
   within 0.01 mm at tested key poses, switched the elevated wrist and bent
   ring finger between sides, and produced a 45-degree difference in head
   direction between the left and right accents. These are properties of
   authored keyframes, not results from an uploaded song.
4. The API and front-end regression suites cover format support, upload cleanup,
   fallbacks, and hand/face control logic. Test counts and screen changes are
   not evidence of professional expression, choreography, or tempo alignment.

## What was actually trained

The CPU pilot in [train_mudra_reference_pilot.py](../scripts/train_mudra_reference_pilot.py) uses the upstream
[Jisha Raj R still-image collection](https://github.com/jisharajr/Bharatanatyam-Mudra-Dataset)
under CC BY-SA 4.0. The training run used 607 images for learning and 168 for
evaluation across eight single-hand classes and reported 85.5% balanced accuracy
and 0.854 macro F1. Filename blocks with adjacent-boundary and duplicate
filters were used; performer identity is unknown, so this is not a
performer-held-out result. The archive, images, classifier weights and logs
stay local. The classifier is not used by Studio and cannot teach timing,
two-hand gesture transitions, facial acting, or music-driven choreography.

## Why no temporal training or release followed

No reviewed source supplied all four of: Bharatanatyam-specific motion,
synchronized music with reusable rights, reliably visible hands and face,
and documented authorization for training and intended distribution.

- [Vibhuti16 Adavus](https://huggingface.co/datasets/vibhuti16/bharatnatyam_adavus)
  publishes under CC BY-NC-ND 4.0; there is no separate verified grant for this
  public product. This work did not use it for training.
- [IIT Kharagpur’s dataset list](https://cvlab.iitkgp.ac.in/datasets.html) provides
  a pose collection. The [authors' sequence paper](https://www.sciencedirect.com/science/article/abs/pii/S1047320322000864)
  describes additional synchronized Kinect recordings, but its data link was
  not reachable and no relevant training or release rights were verified.
- [CMU’s motion library](https://mocap.cs.cmu.edu/) provides permissively
  reusable generic skeletal dance motion but explicitly does not measure the
  fingers; it does not provide synchronized Carnatic choreography or face acting.
- [FineDance](https://github.com/THUSIGSICLAB/FineDance/blob/main/LICENSE)
  is limited to non-commercial research. The [Natya AI prototype](https://github.com/Haritha-reddie/natya-ai)
  has one Tatta Adavu animation and no separate verifiable training license.
- [Murai Labs](https://murailabs.com/programs/meippattu/) describes a relevant
  capture protocol and research program, not an accessible cleared dataset.
  The Zenodo Navarasa releases supply still frames; a package-level label
  does not establish rights to upstream performance footage or expression timing.

Existing in-repository recordings may animate the already-installed local
preview through retrieval. Their local availability does not establish
permission to use them for new training or to distribute them or learned artifacts.

## Input needed for a real training pass

Use the project's local annotation schema at data/schema/nritya_motion_annotation.schema.json, when available. Obtain
consented original Bharatanatyam sessions with multiple trained performers and
several independent musical pieces. Each take needs full body and foot contact
visible, a synchronized clear framing of both hands and face, music and action
on a shared clock, and labels for beat, tala, steps, hand shapes, gaze and
expressions. Record verified scope for the performers, sound recordings and music,
including training and intended deployment. Keep evidence and raw footage private.

Split by performer, recording session and music before extracting overlapping
clips. Establish a held-out comparison against the current phrase retrieval:
annotated foot strikes vs beats; stance stability; joint and finger geometry;
left/right gesture correctness and clean hold/release; independently evaluated
eye, blink, brow and head timing; and review by Bharatanatyam practitioners.
Teachers should review ordinary speed and close-ups, not just designed poses.
Set pass/fail criteria before running a benchmark, including a no-missing-data
requirement for scored hand/face segments and the option to mark a clip uncertain.
Do not deploy or push a model based on an unreviewed static score or on a
synthetic Blender demonstration.

## Running the code on this branch

A normal checkout builds with the existing bundled 3D dancer. New Blender files
and exported GLBs are not committed; nor are raw training data, model weights,
reference images, or test uploads. FFmpeg is required for video soundtrack
extraction. Choreography generation also needs an authorized local motion
catalogue as documented in the main README.

On the original Windows project, the final opt-in asset is
`data/blender/redesign/nritya-bhairavi-style-v05.glb`. If you have a
licensed local copy, copy it to
`frontend/public/models/nritya-bhairavi-style-v05.glb`
and build the frontend with `VITE_NRITYA_BHAIRAVI_PREVIEW=true`. The
older r08 model can be selected separately with `VITE_NRITYA_R08_PREVIEW=true`
and a local `frontend/public/models/nritya-human-dancer-r08.glb`.
If an opted-in model is missing or incompatible, Studio uses the bundled
legacy 3D rig. No automatic external download is attempted.

To reproduce the v05 art privately, start from a licensed copy of the user's
original r01 study, use the versioned r08 builder, then the costume v03 builder,
then the face v05 builder. The scripts' input filenames and Blender CLI usage
are visible in their entry points. All save independent variants; the input
files remain unchanged. The public code does not grant rights in an original
Blender study, a particular performer's likeness, or third-party footage.
