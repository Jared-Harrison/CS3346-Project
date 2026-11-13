# Data provenance

Starter for Housny to complete for the reproducibility appendix.

| Dataset | Source | Licence | Use in this project |
|---|---|---|---|
| Team-recorded sessions | Consenting group members, laptop webcams | Private; never published, deleted after the course | Primary train/validation/test data (leave-one-person-out) |
| MPIIGaze | Public download (2.1 GB) | Non-commercial research | Pretraining or sanity-checking gaze features |
| Columbia Gaze Data Set | Public download | Non-commercial research | Head-pose robustness checks |

## Team sessions

- Recorded with `tools/record_session.py` (15 fps, built-in webcam). Raw video stays in `data/raw/` on the member's own device or the private team folder and is git-ignored.
- Labelled per second with `tools/label_session.py`, following [data_format.md](data_format.md).
- Failure-case sessions follow [failure_case_sessions.md](failure_case_sessions.md) and are recorded after the model is frozen.
- At runtime, frames are processed locally and never stored or sent.

## To fill in

- Consent form version and date each member signed.
- Number of sessions and labelled hours per person.
- Labelling rules agreed with Suntae, and any inter-labeller checks.
