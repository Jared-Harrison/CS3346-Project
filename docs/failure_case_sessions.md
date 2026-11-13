# Failure-case session scripts

Draft for review with Suntae (recording protocol owner). These sessions are reported separately from normal sessions, per proposal section 5, and are recorded only after the model is frozen.

Record each script with `tools/record_session.py` and label with `tools/label_session.py`, setting the condition keys as noted. Session ids: `<person>_fc_<script>`, for example `jared_fc_offscreen`.

## Common setup

- Laptop on a desk at normal working distance, built-in webcam, the person's usual seat.
- Run a phone stopwatch so the script cues can be followed. Labels come from the video, not the cues.
- Every person who consents records each script once (5 sessions, about 50 minutes total per person).

## 1. On-task, off-screen (`offscreen`, 15 min, condition `offscreen_task`)

Measures false alerts on legitimate work away from the screen. Label as `attending` throughout except the phone segment.

| Time | Action |
|---|---|
| 0:00-3:00 | Read or type on the laptop |
| 3:00-6:00 | Read printed notes flat on the desk |
| 6:00-9:00 | Write by hand in a notebook |
| 9:00-10:00 | Look at the screen |
| 10:00-12:00 | Alternate between notes and screen every 10-20 s |
| 12:00-13:30 | Check phone in your lap (label `away`, condition `normal`) |
| 13:30-15:00 | Read or type on the laptop |

Expected: the face-presence baseline will mostly see a face, so it should not alert during notes. A head-pose model may alert, and that is the failure mode being measured.

## 2. Phone with face visible (`phone`, 10 min, condition `normal`)

This is the case the baseline is expected to miss.

| Time | Action |
|---|---|
| 0:00-2:00 | Work on the laptop |
| 2:00-4:00 | Look down at phone held near the keyboard (label `away`) |
| 4:00-6:00 | Work on the laptop |
| 6:00-8:00 | Look at phone held to the side (label `away`) |
| 8:00-10:00 | Work on the laptop |

## 3. Leaving the desk (`leave`, 5 min, condition `normal`)

Sanity check that both models alert when no one is there.

| Time | Action |
|---|---|
| 0:00-1:30 | Work on the laptop |
| 1:30-3:30 | Stand up and leave the frame (label `away`) |
| 3:30-5:00 | Return and work |

## 4. Dim lighting (`dim`, 10 min, condition `dim`)

Repeat script 2 with the room lights off and only the screen lit (or one lamp behind the laptop).

## 5. Glasses (`glasses`, 10 min, condition `glasses`)

Repeat script 2 wearing glasses. People who already wear glasses should record script 2 without them if they can.

## Reporting

`python -m eval.run_eval` already breaks results down by `condition`. In the report, give away F1 and false alerts per hour for each condition next to the `normal` rows, for both the baseline and the classifier.
