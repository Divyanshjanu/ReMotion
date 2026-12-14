# AI Assistance Reflection

Course rule: AI tools may help with code and engineering, but **not** with the analysis of
results. Every "Analysis" part of the report and of `docs/evaluation.md` is written by the team.

## Tools and models

| Tool (model family) | Used by | Used for |
| --- | --- | --- |
| Claude (Anthropic) | Divyansh | Coding assistance, tests, debugging, hardware and Azure setup steps, recording-day checklists, docs structure, checking code review comments against the code |
| ChatGPT (OpenAI) | Mustafa | Code review of PR #22 (`feature/arcade-games`) and the re-review after the fixes |
| Gemini (Google) | Divyansh | Scoping the clinical feature ideas (Clinical insights, 3D Ghost Replay), drafting engineering prompts, sprint planning |

## AI work vs our work

Most of the code was generated with Claude from our feature requests and constraints. What
stayed with the team:

- **Requirements and decisions:** what to build, the constraints each feature had to keep (for
  example: no change to the live game, no change to models or thresholds, additive API fields
  only), and which results go in the report.
- **Data:** recording all four of us (squat, arm raise, angle checks), labelling reps live,
  measuring every pose with a phone level, hand-counting reps, backing up to Azure.
- **Hardware:** running and debugging everything on the Pi 4, OAK-D Pro and Coral, for example
  finding that a camera above head height made standing read about 150 deg so no squat rep
  closed, and moving it to hip height.
- **Testing what the AI made:** running every test and check on our machines and real
  recordings, and catching what was wrong (see Impact), for example the first 3D Ghost Replay
  pinning the hips, which we caught by recording the screen.
- **Operations:** every Git, GitHub and Azure command, deployments, and checking the deployed
  app in the browser.
- **Code review:** pull request reviews by teammates (PR #22: changes requested, fixed,
  re-reviewed, approved).
- **All analysis of results.**

## Stages where AI was used

| Stage | What the AI did | What the team did / checked |
| --- | --- | --- |
| Data | IntelliRehabDS loader (Kinect 25 joints to MediaPipe's 33 points); recorder, trim tool (`--last-rep`, `--head`); step-by-step recording and phone-level instructions | Recorded all sessions with 4 people (Nov 28, Dec 10-11), labelled reps live, measured every angle with the phone level, hand-counted reps, backed up to Azure Blob |
| Model | 1D-CNN, LSTM, contrastive encoder code; leave-one-person-out and template evaluation scripts | Ran training and evaluation on the Mac and on Azure, chose what to report |
| Hardware | OAK-D camera code, headless Pi mode with browser preview, Coral TFLite fixes, Pi commands | Ran everything on the Pi 4 / OAK-D / Coral, found and fixed the camera-height problem |
| Live app and games | Rep cutter, cheat check, coach, Climb game, arcade games (Laser dodge, Lightning mage) and their sprite cache | Chose the game ideas, played every game on the Pi, reported what looked or felt wrong |
| Clinical insights and 3D Ghost Replay | Code and tests for fatigue drift, left/right favoring, painful arc, and the skeleton replay | Scoped the features, wrote the requests and constraints, ran the checks on our real recordings, checked a flagged result by hand (Aseem's squat: last reps about 14 deg shallower), caught the hip-pinning bug in the replay |
| MLOps | FastAPI service, Streamlit app, Dockerfiles, GitHub Actions, MLflow tracking, tests | Ran every command, reviewed and merged every pull request |
| Cloud | Azure CLI steps, deploy workflow to the registry, cloud training job | Ran every command, checked the deployed app in the browser |
| Code review | ChatGPT drafted review points for Mustafa; Claude checked each point against the code and fixed the valid ones | Mustafa reviewed, requested changes, re-reviewed and approved; the team agreed which point was not needed |
| Documentation | README, test plan, cloud docs, final report outline: structure, commands, numbers and code facts | Checked every fact; wrote all analysis, the reflection and the contributions |
| Analysis of results | **Not used.** AI did not write, summarize or interpret any analysis of results | Team wrote all analysis in `docs/evaluation.md` and the report |

## Prompts

All prompts are in [ai_prompts.md](ai_prompts.md), verbatim and in date order, generated from
the chat exports (secrets such as the API key removed; long pasted terminal output cut and
marked):

```bash
python -m experiments.ai_prompts --claude <claude export>/conversations.json \
    --chatgpt <mustafa export>/conversations.json --who-chatgpt Mustafa \
    --match remotion --since 2026-10-01                                          # [MAC]
```

Note: the Gemini prompts (feature scoping, prompt drafting, sprint planning) are not in that
export format. Copy them into `ai_prompts.md` under a "Gemini" heading, so the tools table and
the prompt list match exactly.

## Impact

Observed facts:

- Every pull request runs the test suite and a Docker build before it can be merged.
- AI mistakes the team caught:
  - Clinical insights first broke 3 API tests on the Mac (NaN values in the JSON). We found it
    by running pytest; the fix made every value JSON-safe.
  - The first 3D Ghost Replay pinned the hips, so a squat looked like the legs shrinking. We
    found it by recording the screen; the fix keeps the feet on the floor.
  - Commands meant for the Mac were run on the Pi and the reverse. Every command is now
    labelled [MAC] or [PI].
  - A pip upgrade broke TensorFlow in the conda environment.
  - One ChatGPT review point on PR #22 (adding Pillow to the cloud image) was not needed; the
    other points were real and were fixed with 6 new tests.
- Things AI could not do: run the camera, record people, measure angles with the phone level,
  count reps by hand, or decide what the results mean.

### What was helpful

- [TEAM TO WRITE]
- [TEAM TO WRITE]

### What was limiting

- [TEAM TO WRITE]
- [TEAM TO WRITE]
