# Architecture

## How a movie becomes a screenplay

```
movie ─ ingest ─ shots ─ language ─ transcribe ─ speakers ─ romanize ─┐
                   └──── faces ─ sounds ─ vision ─────────────────────┴ characters ─ story ─ screenplay ─ verify ─ analysis
```

| Stage | What it does | Model or tool |
|---|---|---|
| ingest | probe, 16 kHz audio, embedded subtitles, browser-playable copy | FFmpeg |
| shots | cuts, dissolves, fades | TransNetV2 |
| language | speech segments, language of each, weighed against the whole film | Silero VAD, Whisper large-v3 |
| transcribe | words with times | Hima-ASR for 11 Indian languages, Whisper large-v3 for the rest |
| speakers | who spoke when, voices linked across the film, overlap | pyannote segmentation 3.0 + CAM++, through sherpa-onnx |
| romanize | original words in Latin letters | IndicXlit, cutlet, pypinyin, CATT, own Korean and Arabic rules, uroman |
| faces | tracking, identity across the film, lips against sound, camera motion, shot size | YuNet, SFace, LR-ASD, OpenCV |
| sounds | music, singing, effects, silence | CED-small |
| vision | a first impression of each beat of a shot: place, light, titles, looks | Qwen3.5-9B through llama.cpp |
| characters | faces joined to voices, names from dialogue | rules + Qwen3.5 |
| story | long runs of shots watched in order, then the action written and checked claim by claim | Qwen3.5 |
| screenplay | scenes, headings, dialogue and action put together | rules + Qwen3.5 |
| verify | four independent checks | Whisper, uroman, Qwen3.5 |
| analysis | acts, turning points, arcs, kept apart from the script | Qwen3.5; everything else is measured |

Each stage is its own process, so video memory is released between models, a crash stays contained, and stopping the
process is a safe pause. A stage reads and writes JSON files in `data/<movie>/` and saves finished items to an
append-only checkpoint. `app/pipeline.py` lists stages as `module:function`: to replace a model, point a stage at another
function that writes the same file. The queue is a SQLite table and survives a restart. One stage runs at a time.

## Decisions that matter

- **Names are never written into text.** Actions store `{c12}`, so a rename reaches every line. The vision model sees
  faces boxed as P1, P2 and writes those labels.
- **Never translated.** Transcription always runs in the spoken language. Romanized lines are compared by consonants with
  a second, unrelated romanizer; a translation would fail that check.
- **Two listens.** Indian-language lines are heard by Hima and by Whisper. Other lines are decoded twice. Disagreement
  sends the line to review with both readings.
- **Story before detail.** A shot on its own is ambiguous: a chopstick looks like a knife, a man from behind like a woman.
  The model first watches up to 45 beats in order and settles people, props, places and what is imagined. Then it looks
  again at a few shots with up to four frames a second and writes. This close look is told who, where and with what, but not
  what the first viewing thought they were doing, because it would repeat a wrong guess.
- **Wrong claims cause a second look.** Every line is split into claims and checked by a sceptical prompt. If a claim is
  contradicted, the passage is written again with that fact, and checked again.
- **At most four questions.** Where the script, the first viewing and the single stills disagree, the model is asked to pick
  from the picture twice, with the answers in both orders. Points it wavers on become questions, and so does an object the
  whole viewing saw differently. An answer rewrites just
  the passages it touches; lines the user edited are left alone.
- **Scene breaks are proposed by the story and settled by pictures.** Where speech runs over a
  proposed break, the model compares the frames on both sides. A shot matching an earlier camera setup never starts a scene.
- **Unknown stays unknown.** No name is given without it being heard in dialogue; otherwise a character is
  MAN 1, WOMAN 1 and so on. Headings omit a time of day that cannot be seen. (O.S.) is only written when nobody unidentified is in shot.
- **Confidence is the weakest check**, not an average. Below 0.6 a line goes to review.

To add a romanizer, write `fn(text) -> (roman, confidence)` and register it in `MODULES` in `app/romanize.py`.

## What was compared (December 2026)

| Considered | Outcome |
|---|---|
| faster-whisper (MIT) | used |
| WhisperX (BSD) | not used: some alignment models are non-commercial, and it needs one per language |
| Hima-ASR (Apache, plus Gemma terms) | used; keeps English words in Latin inside Indian speech. Runs its own Python code, so the revision is pinned |
| indic-transcribe-flex, pyannote community-1 | gated downloads |
| sherpa-onnx (Apache) | used for diarization and sound tags without an account |
| PySceneDetect (BSD) | TransNetV2 (MIT) also finds dissolves |
| InsightFace models | non-commercial; YuNet (MIT) and SFace (Apache) used |
| Qwen3.5 (Apache) | used. InternVL3.5 is a workable alternative |
| IndicXlit (MIT) | used, in a CTranslate2 conversion; the original needs fairseq |
| Aksharamukha | AGPL, and academic rather than everyday spelling |
| uroman | used as fallback and second opinion; its licence asks for credit in publications |
| OmniScript | closest research to this app, but its weights are not released |
| video-to-screenplay | needs a paid cloud API |
| StoryToolkitAI, movie2story | GPL |
| StoryTeller, shot-by-shot, ca-subtitle | research code; the labelled-face idea comes from this line of work |

Also used: fpdf2 (LGPL), FastAPI, cutlet, pypinyin, CATT. Check each licence before distributing the app.

## Limits

- Faces seen only from behind or in the dark cannot be linked to a voice. A voice never seen speaking stays "VOICE n".
- Similar-looking or heavily made-up people may be merged or split. Merge or reassign them in the interface.
- The vision model misses and misnames small things. The checks and questions catch some of this, not all: a mistake the
  model is sure about is not asked about.
- Cantonese, Persian and Hebrew go through uroman. Unwritten vowels are lost, and the confidence is lowered to say so.
- Shot size is measured from faces, so shots without a face have none.
- Redoing the characters stage or anything before it discards names you gave; the app asks first.

## What has been tested (on a laptop NVIDIA GPU with 12 GB)

| Checked | Result |
|---|---|
| 5 min each of Charade (1963), a 1937 Ozu film (MOV) and Mother India (MKV); 2 min of Mayabazar in AVI | every stage ran except speech and Romanization; Charade later ran in full |
| Mayabazar, 3 h 04 min, 1080p | audio, 1,079 shots, sounds and speech segments for the whole film; face tracking stopped at about 15 minutes |
| Linking 9,000 synthetic face tracks | 11 s, no mix-ups |
| Songs | sung passages the speech detector rejects are found: 13.5 minutes in Mayabazar |
| Interface | playback sync, seeking, search, editing, renaming, bookmarks, timeline, analysis, pause and resume |
| Story step and questions | three clips of 1 to 5 minutes; answering two questions corrected an object and a scene heading in 52 s. The story step took about as long as the clip or up to four times longer; no full film yet |
| Side-by-side video | picture, sound and script timing measured on a 5 minute clip, which took 24 seconds to make; no full film yet |
| Exports | all seven formats; Final Draft files have not been opened in Final Draft |

**Speech and Romanization models.** In a first short test, Hima transcribed four short demo clips
sensibly (Tamil, Hindi, Telugu, Malayalam) and kept English words in Latin. IndicXlit spelled common Hindi words like
English ones, hence `EVERYDAY` in `app/romanize.py`. Whisper wrote "Thank you." for plain noise. Only
detected speech or song reaches it, and known stock phrases need high certainty, but a bare "Thank you." is not filtered. CATT was only imported.
The clips above used placeholder words on the real speech timings. A short Tamil video has since gone through every
step with its real dialogue. It read sensibly, but nobody has checked it against a correct transcript, so accuracy is
still unmeasured.

Processing takes roughly 1.2 times the length of a 360p video, just under half of it transcription. By the same rate a film of 2 h 35 min
takes a little over 3 hours. More talk, faster cutting or higher resolution adds time.
