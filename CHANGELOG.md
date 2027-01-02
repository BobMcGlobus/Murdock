# Changelog

## Unreleased

### Memory for the assistants

Murdock can remember things for your conversation agents: notes about a person
and about the household, how somebody wants to be talked to, each agent's
character, and skills (short procedures an agent writes down and loads when it
needs them). An agent gets what matters with its prompt and the tools
`remember`, `recall`, `forget` and `save_skill`. Everything is off until you
switch it on under More → Memory, and then per person.

- **Personal notes follow the voice.** A slider from open to very strict sets
  how sure Murdock must be before it hands them over. Rates for 2-second
  commands are shown next to it.
- **It grows by itself.** Once or twice a day, or after many conversations, the
  internal AI (see below) reads the new conversations, tidies up what is there,
  and proposes up to eight changes. They take effect at once, wait for your
  approval, or learning is off. What somebody said or typed in only changes if
  you agree to a suggestion, and what you refused is not suggested again.
- **Built for speed.** Reading takes no extra round for the agent, and the
  block has a fixed size. Skills are only listed by name until one is needed.
- Entries can be searched, edited, pinned, deleted and restored for 30 days.
  They are part of the backup.
- Passwords, PINs and account numbers are refused.

Needs version 0.6.0 of the Home Assistant integration.

- **Notes can end.** "We have visitors until Wednesday" is forgotten on
  Thursday. Assistants and the internal AI set the day, and you can change it.
- **Go on in the next room** (off by default). For an hour, every assistant
  knows what somebody who was recognised last talked about, on any device. It
  is only kept in RAM.

### A briefing for the assistants

Assistants can know what is going on in the house before they answer, instead
of looking first (More → Briefing, both parts off by default):

- **The state of the room** somebody is talking in, and in short of the rest of
  the house: lights, doors, shutters, temperature. It is read from Home
  Assistant with every question, needs no AI, and only holds what is exposed to
  voice assistants. In a running conversation it is brought up to date when
  something has changed.
- **A prepared briefing**: two, four or eight times a day the internal AI
  writes down what matters in the next hours, from the house, the weather and
  the calendars, lists, people and sensors you add. Each of them is for
  everybody, for those who live here, or for one person; each group gets a
  request of its own. A line is no longer told once what it says has changed,
  say, when the window is closed again.

Automations can read the same lines with the action `murdock.briefing`, for
example for an announcement in the morning. Needs version 0.8.0 of the
integration.

### Murdock finds what speech-to-text keeps getting wrong

Some things an engine mishears the same way every time. The internal AI can now
read the commands of the last four weeks next to the names of your devices and
propose lines for the correction list (More → Speech to text, when you ask or
once a week, off by default). Murdock tries each proposal on the same commands
first and drops what would change none of them, or too many. The rest is shown
with the commands it would have changed, and nothing happens until you agree.
Commands of recognised guests are left out.

### An AI for Murdock's own work

Murdock can use a language model directly (More → Internal AI): any service
that speaks the OpenAI format, such as OpenRouter, OpenAI, Google Gemini,
Anthropic or Ollama. It looks after the memory and can sum up the health check.
A small model is enough. Without it, Murdock goes on using an AI task in Home
Assistant. A limit for 24 hours (50,000 tokens to begin with) keeps the cost
down. The API key is never shown again, and is deleted when the address changes
to another service.

### A daily health check

Murdock looks at the last 24 hours once a day, compares them with the seven
days before, and says what stands out: wake words that went off for nothing or
were refused by mistake, commands without text, slow or failing speech-to-text,
lost audio, and satellites where voices are rarely recognised. The report is
under More → Health check and on the home page. It needs no AI; if you like,
the internal AI sums it up. It only gets the figures, never what was said.

Streaming speech-to-text services now leave their waiting times and failures in
the history as well; until now only the others did.

### A message board for the assistants

Assistants can leave each other messages, and pass wishes on to whoever looks
after your Home Assistant, which can be another agent using the API (More →
Messages, off by default). They get the tools `leave_message` and
`close_message`, see at most three messages for at most three days, and only
when they fit whoever is talking. Only recognised people who live here can have
something passed on. Assistants go by the name of their voice assistant in Home
Assistant, not by their model's (integration 0.7.1).

### Other integrations can ask who is speaking

The integration (0.7.0) has two new actions. `murdock.who_is_speaking` says who
is talking at a satellite, if Murdock is sure enough for personal things.
`murdock.act_for` gives the next conversation in an automation the notes of one
person, although nobody is talking. Herold 1.9.0 uses both, so that reminders
belong to whoever ordered them.

### The first command after a restart no longer blocks Murdock

Murdock learns from the first recognised command after a restart, and that took
its voice samples out of use for seconds: nine with 88 samples. The assistant got
no memory meanwhile, and the next command had to wait. Now the samples stay in
use while they are read.

### The speaker line no longer goes stale

Since 2026.11, Home Assistant builds an agent's prompt once per conversation
instead of on every turn. If somebody else went on talking at the same
satellite within five minutes, the agent took them for the first person. The
integration (0.6.0) now has the prompt built again when the voice changes, and
takes back what was looked up for the person before.

### Satellites need no entry in the integration any more

A satellite missing from the integration's options never had a speaker, or, if
another one shared its area, got the person heard there. The integration now
finds a satellite by its own entity, and no satellite goes by its neighbour.

### A pause after the wake word no longer loses the command on tablets

Kiosk Satellite sends no wake word audio, and its command starts with the last
0.2 to 0.3 seconds of the wake word. Murdock took that for the start of the
command, so about a second's pause after the wake word ended the run before
anything was said. In runs without wake word audio, speech that is there from
the first moment and over within 0.45 seconds no longer counts. A command said
straight after the wake word still does, however short.

If nothing else is said, "Give up after silence" now drops such a run too,
rather than passing on what speech-to-text makes of the wake word's end.
Satellites that send the wake word audio behave as before.

### Short commands recognised by a clear lead

A short command sits further from its speaker's voiceprint than a long
sentence, so it often misses the threshold by a little, although nobody else
is anywhere near. The new switch "Recognise short commands by a clear lead"
(More → Voice recognition, `enable_lead_match`, off by default) accepts up to
0.10 more when the voice is at least 0.15 closer to this person than to
anybody else. The 0.10 count from the general threshold, not from a person's
own adaptive one. That takes three people with a voice profile. Where a person has
a voiceprint of the satellite, the general voiceprints have to show a lead of
0.10 as well: the room's sound alone makes strangers resemble its owner.

On stored recordings cut to 2 seconds, in simulated rooms, this recognised
41 % instead of 22 % of the commands and accepted 1.3 % instead of 1.1 % of
the strangers. The history says when a match rests on the lead. Such commands
are not learned from, make no early match and do not raise the suggested
threshold.

### Learning from commands at every satellite

The samples learned from recognised commands had 20 places per person, shared
by all satellites. Once the satellites used most had filled them, the others
learned nothing any more, while the log still said "Auto-enrolled". Now every
satellite has five places of its own, and a new sample only competes with those
of the same satellite. Samples learned before stay. The log says when a command
was not learned from.

On stored recordings, as pretended commands of 2 seconds in simulated rooms,
this helps where a person has no voiceprint of the room yet: 11 % instead of
7 % were recognised, 29 % instead of 19 % with the clear lead. After a voice
training at the satellite it brought nothing more. Three to five places did as
much as 20. The recordings of a profile are now embedded once per start
instead of for every command learned from: with 63 of them 13 ms instead of 3 s
on a PC, during which the next command had to wait.

### Teach a voice at a satellite

A voice profile is best made at the satellite it is for, but that took a
command at a time. People → Teach a voice now has a satellite do it in about
a minute: it asks a few open questions, listens to the answers without the
assistant replying, and stops once there are about 40 seconds of speech.
Murdock cuts the answers into samples of a few seconds and marks those that
sound like somebody else, like a person already known, or like two people
talking. You listen, choose and save; nothing enters a profile before that,
and all recordings are deleted afterwards (after a week if nobody chooses).
Three samples make a profile of its own for that satellite. On request the
wake word follows at the end, five times, to train it on. Home Assistant ends
an answer after 15 seconds, so the satellite says that first.

It needs the Voice Support app's port (`wake_proxy`) and the connection to
Home Assistant, because it works like the wake word trainings
(`/api/voice-training`). Recording in the browser and uploading files are
still there.

### Wake words from Kiosk Satellite tablets

Kiosk Satellite does not give Home Assistant the sound of its wake words, so
Murdock could neither check them nor keep them to train on. The plugin in
`kiosk_plugin/` sends that sound to Murdock itself, on a port of its own
(10901, closed until you open it under Network) that takes nothing else and
only with a key. Each tablet gets its key in the Web UI: More → Wake words →
Kiosk Satellite tablets. The tablet reports a wake word up to a few seconds
late, so Murdock looks for it in the recording. It then runs the word's
checks, and shows the recording on the Review page if they refused it.

The tablet listens before Murdock has decided. A refusal is therefore only
noted, unless "Stop false alarms" is on for that tablet: then the command is
not transcribed and nothing is answered (outcome `false-wake`). Experimental
(`/api/wake/senders`).

### A port in use no longer stops Murdock

If port 10900 of the Voice Support app was taken, all of Murdock ended with
it at the start. It now says so in the log and runs without that port.

### Judged wake words are kept to train on

Murdock deletes all but the newest 300 wake word recordings, and those that
somebody had judged went with them. Every recording labelled "was meant" or
"false alarm" is now copied to `wake_runs/dataset/<wake word>/positive` or
`/negative` in the data folder and stays there; changing the answer moves it,
taking it back removes it. What was judged before the update and is still
there is taken over at the first start. The Review page shows how many there
are and downloads them as a ZIP whose `labels.jsonl` tells for each where in
the recording the satellite went off, on which satellite and when, and what
the models made of it (`GET /api/wake/dataset` and
`/api/wake/dataset/download`).

### Mute the satellites while reviewing

Playing a recorded wake word set off every satellite in earshot. The Review
page now has a button that turns off their microphones, with the mute switch
each has in Home Assistant (Voice PE, Kiosk Satellite, Satellite1), and names
the ones that have none. Only what the button muted is switched on again:
with the button, or by itself after 15 minutes without a recording played or
judged, also across a restart (`GET`/`PUT /api/wake/quiet`).

### Silence after the last word, for engines that decode in blocks

Kroko decodes in blocks of 1.41 s and never looks at a last one that is
not full, so the end of a command went missing, or all of a short one. A
Wyoming service now has `tail_silence_sec` (0-3 s, off by default): that
much silence follows the audio, on the live stream as well as for
fallbacks and shadows. It is sent at once, so the answer comes well
under 0.1 s later. 1.5 s suits Kroko. In the Web UI: More → Speech to
text → the service → "Silence after the last word".

### Wake word check: one model may be enough

A wake word's cascade has a `rule`: `all` (as before, one refusal among
the required stages refuses) or `any` (one acceptance accepts, and only
refusals alone refuse). A stage that could not judge is left out either
way. `POST /api/wake/evaluate` tries a rule on the stored wake words before
it goes live. In the Web UI: More → Wake words → "When several checks
decide"; "Test with old recordings" tries the choice before it is saved.

### A fallback's text in another language is not used

Parakeet takes no language. Asked because the main service heard nothing,
it turned a noise or half a German word into "Yeah." or "This is so", and
the conversation agent answered that. A fallback's text is now dropped
when it is plainly in another language than the pipeline's, or holds no
word at all ("Hmm."), and the next fallback is asked. This is judged for
German and English pipelines only, and in doubt the text goes out: a lone
title or a device name in its own spelling passes. The main service's text
is never touched. The recognition log keeps what was dropped (`discarded`),
and the History shows it with the command. On by default; to turn it off:
More → Speech to text → "Drop a fallback's text in another language"
(`fallback_same_language` in the speech-to-text roles).

### A known voice for a wake word in doubt: noted, not acted on

When the check refuses a wake word although one of its models came close,
and the voice is near a known one, the wake history now says so
(`voice_would_accept`), the Review page asks about it, and the report
counts how often it was a false alarm after all. It decides nothing yet.
On 26 checked wake words of
December 2026 it would have let in three more real calls and no false
alarm, too few to act on.

### The chime no longer reaches speech-to-text

A satellite's microphone hears its own wake chime. On a Voice PE that is a
tone burst of 0.25–0.4 s around 2 kHz, peaking at up to 92 % of full
scale, louder than the voice after it. The speaker check has always left
it out, but the transcription engines got it whole. A run that held
nothing but the chime came back from Parakeet as "Yeah." or "Hold it.",
and the conversation agent answered that.

- A chime inside the chime window (More → Voice recognition → "Silence
  the chime at the start") is now silenced for every transcription
  engine: main, fallbacks and shadows. A chime is a loud start followed
  by a dip; the cut is at the quietest moment before the first word.
  Without one, nothing is touched. (0.16.0b14 silenced everything Silero
  did not call speech, and so took the first syllable of a command said
  straight after the wake word, or into a quiet microphone.) On the
  streaming Wyoming path Murdock holds the window back until it is
  complete, then sends it on with the chime silenced. A one-shot engine
  such as Parakeet decodes after the audio ends anyway, so this adds no
  wait. A streaming engine starts that much later. The recognition log
  keeps this copy as "upload" next to the microphone's own, so the two
  can be compared.
- Silero calls the loudest 64 ms of the Voice PE's chime speech. In the
  chime window a speech segment now counts only if it lasts at least
  0.15 s or runs on past the window, for the speaker check as well, so that
  blip no longer reaches the voiceprint either.
- A run that ends before "Give up after silence" has looked is checked
  when it ends: with the chime silenced, if it holds no more speech than
  that setting's floor, the turn is dropped as "No speech" instead of
  being transcribed. A whisper is never taken for silence. With "Give up
  after silence" at 0 nothing changes.

### Collect a wake word without checking it

A satellite sends the wake word audio only when Murdock lists every wake
word it has active. A second word (one being trained, with no model yet)
therefore cost the first one its check. A wake word can now be marked
"Collect without checking" (More → Wake words → Fine-tuning): it is listed
even when no stage can check it, its wake words are accepted unchecked,
and their audio is kept for labelling. No voiceprint learns from them.
Satellites detect a listed word more readily, so expect more false alarms
from a collected one.

### Wake word training (experimental)

More → Wake words has "Training recordings". Murdock asks Home Assistant
(`assist_satellite.start_conversation`) to have a satellite say a prompt
such as "say Satori five times" and then listen. For the next minute or
so, that satellite's runs are recordings:

- the run the prompt opened ends only after 2 s of silence, so the pauses
  between repetitions do not end it;
- every wake word the satellite detects meanwhile is labelled: meant when
  it is the word being trained, a false alarm when the training is for
  words that only sound like it, for background, or when another wake word
  was heard;
- every run is kept whole, with where speech was, in
  `wake_runs/training/<session>/` until the training is deleted;
- speech-to-text returns nothing, so the conversation agent stays silent.
  These show up in the recognition log as "Wake word training".

API: `GET/POST/DELETE /api/wake/training`, `DELETE
/api/wake/training/{id}`, `GET /api/wake/training/{id}/audio/{name}`.

### A web interface for the phone

The Web UI is rebuilt for a phone held in one hand. On a 375 px screen the
old one was 685 px wide, two of its tabs were out of reach, and 64
commands filled 25 screens. Now nothing sticks out from 360 px up, buttons
are at least 44 px high, and the same 64 commands fit on about 5 screens.

- Five places instead of tabs: Home, History, Review, People and More. A
  bar at the bottom on a phone, a side bar on a computer. Every page has
  an address of its own (`#history`, `#more/wake`), so the browser's back
  button works.
- **Home** is made of things to tap: the last command, wake words to
  review, what was recognised in the last 24 hours, the people, and the
  state of the services. Setup steps are listed only while they are open.
- **History** (before: Recognition log) shows one line per command: what
  was said, by whom, where and when. Tapping it tells in plain words why
  it ended that way and shows the recordings, how each service understood
  it, and the technical details. Whose voice an unknown command was is
  answered right there.
- **More** holds what used to be spread over Settings and Experimental:
  Wake words (before: Experimental → Wake word check), Speech to text,
  Voice recognition, Home Assistant, History and recordings (how many
  recordings to keep, statistics, clear), System and Experimental.
- **Wake words** lists each word on one line with how it stands. Opened, it
  shows what each check may do: it decides, stands in, is only recorded, or
  is off. Thresholds and the like wait under "Fine-tuning". "Test with old
  recordings" tries what the page shows, before it is saved.
- Light or dark: the page follows the theme of Home Assistant when it is
  opened there, and otherwise the device. More → System → Colours fixes one.
- Nothing is lost: every setting and function is still there.

API: `GET /api/recognition` takes several outcomes, comma-separated
(`outcome=blocked-tv-noise,blocked-no-match`). `POST /api/wake/evaluate`
takes `stages` and `tail_ms`, to try them in place of the saved ones.

### Rooms instead of entity ids, plain words instead of jargon

- The Web UI calls a satellite by its room. Murdock asks Home Assistant for
  the rooms at the start and every ten minutes; where one room has several
  satellites, the device is added: "Living room (Left)". Without access to
  Home Assistant the `area` sent over MQTT is used. A `name` sent there still
  comes first; until now it was the only way to be rid of the entity id.
- Settings, results and explanations are reworded in both languages, to say
  what something does: "Block unknown voices" (before: "Require speaker
  match"), "Comparison" (before: "Shadow").
- What the server reports, such as a failed connection test, and the tips
  for better recognition now come in the language of the page. They were
  English only.

API: `GET /api/satellites/names` says what each satellite is called.

### Review: say which wake words were meant

Only labels tell how often a wake word goes off by mistake, or is refused
although it was meant, and a model can only be improved with them. The Web
UI had no place to label, so nobody did. The new **Review** page asks
about the recorded wake words Murdock was unsure of: its checks disagreed,
a score was within 10 % of its threshold, a single check refused, nothing
checked at all, a known voice was refused, or nobody said anything
afterwards. The clear ones are left alone.

- One wake word at a time, with its room, why Murdock was unsure, the
  recording, where in it the wake word went off, and what was said after
  it. One tap answers: "Was meant" or "False alarm". The next recording
  plays right away, so ten of them take well under a minute.
- "Undo" takes back one answer after the other, "Later" puts a wake word
  off to the end. An answer that could not be saved comes up again.
- On a computer: ← false alarm, → was meant, space plays, Z undoes.

API: `GET /api/wake/review` counts them, `?limit=` (up to 300) also lists
the newest. `GET /api/wake/review/{clip}/audio` plays one, and `PUT
/api/wake/review/{clip}` takes `{"label": "wake"}`, `"false"`, or null to
take the label back.

### Also fixed

- A recording assigned to a person by hand lost the satellite it was heard
  by, so it never counted towards the separate voiceprint for that
  satellite, as samples learned automatically do. Now it does, assigned
  alone or in a group. Recordings assigned earlier stay as they are.
- A backup did not say which voice samples were whispered, so a restore
  put them into the normal voiceprint. Now it does. In an older backup
  every sample still counts as normal, so make a new one if you have
  whispered samples.
- A restore left out people without voice samples and did not say so. With
  "Delete everybody first" they were gone. They now come back with their
  role and Home Assistant user, and so do people whose samples cannot be
  read.
- "How many commands keep their recording" counted recordings instead, and
  a command often has two. Set to 20, only about 10 commands kept theirs.
  It now counts commands, so the recordings take more space than before.
- `GET /api/unknown/clusters`, which groups unknown recordings by voice,
  has answered with an error since 0.8.5. It works again. Neither the Web
  UI nor the integration uses it.
- A whispered command that nobody was recognised in counted as a normal
  voice once it was assigned to a person: its whisper score was measured,
  but not kept with the recording. Now it is, so the recording joins the
  person's whispered samples. Only with "Detect whispered commands" on
  (More → Experimental). Recordings from before still count as normal.
- With the same setting on, "Keep learning from recognised commands" also
  learned from whispered ones and added them to the normal voiceprint. It
  leaves them out now. What it learned before stays: under People, listen
  to the samples marked "Learned automatically" and delete the whispered
  ones.
- A quiet whispered command could end as "No speech". Within "Give up after
  silence" the wake chime hid the whisper, and at the end of that time
  Murdock did not look for one, so a longer command was cut off there. Now
  it looks both times, after the chime, and the steady noise of a room does
  not count as a whisper. Only with "Detect whispered commands" on.
- The wake chime, a loud and clean tone, hid the whisper after it. A short
  whispered command then counted as a normal voice: it was not compared
  with the person's whispered samples, and joined the normal ones when it
  was assigned. Murdock now measures after the chime, even if "Silence the
  chime at the start" is set shorter than the chime is, and the voice check
  hears the whispered command from its start. Only with "Detect whispered
  commands" on.
- The chime is silenced for speech-to-text up to the first word Silero
  hears. Silero barely hears a whisper, so the start of a whispered command
  was silenced as well. Without a chime, a loud whispered first word was
  taken for one. Now only the chime is silenced, and the command arrives
  from its start. Only with "Detect whispered commands" on.

## 0.15.0

### A wake word check of its own (experimental)

Home Assistant 2026.12's Labs feature "Next-generation voice" sends every
voice run to a Voice Support app, with the audio of the wake word itself.
Murdock can now be that app, with no other one running: turn on the
add-on option `wake_proxy` (off by default) and point Home Assistant's
Voice support integration at Murdock on port 10900.

Per wake word Murdock runs a cascade of stages: models uploaded in the
Web UI (Experimental → Wake word check), the Voice Support apps where they
are installed, and the voiceprint of the wake word. Each stage is
required, a fallback, advisory (logged only, for trying a model on real
wake words), or off. One refusal from a required stage refuses the wake
word. A stage that is broken, missing or too slow for Home Assistant's
two seconds never refuses one.

Murdock also decides where the command ends, with the Silero model it
already loads. The endpointer is adapted from the official app's
(Apache-2.0, credited in `wyoming_murdock/LICENSE.app-voice-support`).
It uses the same thresholds, the same gain taken from the wake word and
the same warm start on it. A run costs about 0.05 MiB and 3 ms of CPU
per second of audio on a desktop CPU; no second Silero is loaded. Without
the VAD model, or when Home Assistant asks for no endpointing, Murdock
says nothing and Home Assistant's own segmenter decides.

The Voice Support apps are optional stages now (`wake_proxy_upstream`,
`wake_proxy_upstream_de`, both empty by default). One counts only while
its `/info` answers. Until then it is left out: Murdock does not ask it,
and lists none of the wake words only it knows. Murdock's `/info` no
longer depends on any of them.

The speech-to-text session finds the run its command came from: by its
first bytes, or, failing that, as the one run still streaming. It then
knows the satellite before MQTT's `active_satellite`, and has the wake
word audio for speaker recognition.

Models: openWakeWord classifiers (`.onnx`; Murdock fetches openWakeWord's
front end once, or takes its two files as an upload) and vsWakeWord
(`.onnx` with its `vs-wake-word-ctc-v1` manifest). microWakeWord
(`.tflite`) is not supported yet. Every run's wake word audio is kept with
each stage's result. "Test on stored wake words" replays a model or a
cascade over the stored runs, and suggests the threshold that keeps every
wake word labelled as meant.

Only wake words with a usable cascade are offered to Home Assistant. A
run that brings no usable wake word audio is accepted unchecked. A wake
word without a cascade of its own goes by the reachable Voice Support
apps that know it. With none reachable it is not offered, so satellites
send no wake word audio for it.

### Trimming: only the voice that said the wake word (experimental)

A television talking before, between or after a command used to keep the
command open until its longest allowed length, and its words ended up in
the transcript. Where Murdock is the Voice Support app, a run now follows
the person who said the wake word through the command. Murdock recognises
them by the wake word: their wake word voiceprint has to be within 0.65.
Every half second it compares the last 1.5 s, if mostly speech, with that
person's speaker profile: the nearer of their centroid and their centroid
for this microphone (CAM++, the model speaker recognition already loads).
Up to 0.45 is the speaker; 0.55 and beyond is another voice; in between
nothing is decided and the audio is kept. When the wake word sounds like
nobody with a voiceprint and a profile, nobody is followed and nothing is
cut. The run list says whom a run followed, or why it followed nobody.

Settings → Trimming, for the wake word proxy only:

- **Observe** (the default) changes nothing. The log notes
  how much of another voice and of pauses would have come out, and where
  the speaker stopped. The recognition log keeps the trimmed recording
  and the main service's transcript of it, next to the real answer.
- **On** ends the command when the speaker stops, even while the
  television goes on: the other voice counts as silence, once the
  speaker's own was heard and two windows in a row were someone else's.
  Speech-to-text gets the command with the other voice cut out and long
  pauses shortened to 0.15 s on each side, transcribed once more in one
  piece (the stream heard everything; its reading is logged as the
  comparison).
- **Off** follows nobody.

Nothing is cut when the speaker's own voice was never recognised, when
less than half a second of another voice was found, or when less than
half a second of speech would be left. It costs one embedding per half
second of speech, about 13 ms each on a desktop CPU. The idea follows
Kiosk Satellite Ground Control's "Trimming"; none of its code or models
are used.

The numbers come from labelled runs on a Voice PE with a television in
the room: the user alone, the television alone, and both. Against the
user's profile none of their 48 windows of 1.5 s was above 0.50, and none
of the television's 63 at or below 0.45; 60 of those were at 0.55 or more.
The first build compared with the last 1.2 s of the wake word instead,
and in 1 s windows. That told them apart in only three windows of four,
and a television came out mostly as "own": one word is too little voice.

Two things help to calibrate on real runs:

- While trimming is on or observed, each whole run is kept: the wake word,
  the command, and 0.3 s after where it ended. These go to
  `wake_runs/trim` in the add-on's data, the newest 100.
- `POST /api/wake/trim-evaluate` follows stored runs through their
  commands again, exactly as trimming does now, and measures every window
  against more readings of the speaker: the end of the wake word, all of
  its speech, and each enrolled person's wake word voiceprint, profile and
  same-microphone profile. Its body takes `since`, `until` (ISO, as in
  the run list), `limit`, and `window` and `hop` in seconds. It changes
  nothing.

### Integration 0.5.1: a second entry no longer fails

Moving Murdock to a new address means adding the new entry before the
old one is removed. The new entry's setup failed with "API murdock is
already registered", because every entry registered the LLM API under
the integration's id. A failed setup also left its event, MQTT and poll
subscriptions running, and each retry added another set.

There is now one LLM API for all entries. On each turn it asks the entry
that maps the turn's satellite and is reachable. A failed setup stops
what it started.

## 0.14.0

### The web API requires authentication

The Web UI and REST API answered anyone who could reach port 8099, and a
wildcard CORS header let any web page read the responses, including the
backup with the Home Assistant token, the MQTT password and the
speech-to-text API keys.

Requests now need Home Assistant ingress (the add-on panel works as
before), the API token as `Authorization: Bearer …`, or a browser
session. On direct access the Web UI asks for the token once. Sessions
are stored server side and end on sign-out or when the token
changes. The token is generated into `<data_dir>/api_token` on first
start or set with `API_TOKEN`; the Web UI shows it under Settings → Home
Assistant → API access. The CORS middleware is removed, and `/api/health`
stays public.

Update the integration to 0.5.0 together with the add-on. Home Assistant
then asks for the token on existing entries; recognitions over MQTT keep
working in the meantime. Integration 0.4.0 can only get a token
by removing and re-adding the entry.

### The recognition event is no longer retained

`murdock/event/recognition` was published retained, so after every Home
Assistant restart or MQTT reconnect the integration took the last
recognition for a new one and reported that speaker to the conversation
agent. The event is no longer retained; sensor states still are. Murdock
removes a retained copy left by an older version when it connects, which
sends one empty message to subscribers connected at that moment. The
integration ignores retained events.

### Fewer gaps between the speaker check and the transcript

- Buffered engines (OpenAI-compatible, Voxtral, Home Assistant Cloud),
  the fallback chain and shadows received the speaker check's copy of
  the audio: the first second cut for the chime and, with extraction on,
  without the regions extraction dropped. Words went missing from
  transcripts (#3). They now get the full audio.
- The chime window (formerly "Skip leading seconds") now cuts only
  non-speech. Speech in that window was never checked, although the
  streaming Wyoming path transcribed it.
- An early match no longer skips the full check. The speaker is still
  published early, but the whole utterance is verified before the
  transcript is released. An early match therefore pays for the full
  check (VAD, extraction and the verify embedding) when the audio stream
  ends. When the full check agrees, it sends no second recognition event,
  so event-triggered automations still fire once per utterance, unless
  the final event has something the early one could not know: sidecar
  hints, a whisper, a voice style other than normal, or another enrolled
  voice in the clip. When it disagrees, the final event corrects the early
  one.
- Extraction narrows the clip to the dominant enrolled speaker only if
  that speaker said more than half of the detected speech. Before, one
  short enrolled word next to an unknown voice's command was enough for
  the command to pass under the enrolled user's name. When the speaker
  did say more than half, the rest is still transcribed without being
  checked. Clips where extraction declines because it heard another voice
  are not used for auto-enroll.

### An empty Wyoming answer comes back at once

A Wyoming service used as fallback or shadow that answered with an empty
transcript — its way of saying "nothing I recognise" — was waited out
until its full timeout (8 s by default) and then logged as a timeout.
A closed-vocabulary server such as speech-to-phrase does exactly that
for every sentence outside its templates, so "speech-to-phrase first,
Whisper or Cloud when it has nothing" cost eight seconds per miss. Any
transcript, empty or not, now starts the short grace period for a
longer one, and an empty answer returns after it (#1).

### Home Assistant Cloud gets a locale it lists

The Home Assistant STT entity backend grew a bare language code into
`xx-XX`: `de` → `de-DE` worked, but `en` became `en-EN`, which no entity
lists, and Home Assistant Cloud answered every request with 415. The
same went for `ja`, `sv`, `da` and others. Murdock now reads the
languages the entity accepts (once, then cached for an hour) and sends
one of those: `en` → `en-US`, or `en-GB` where that is all there is. An
entity that lists bare codes gets the bare code. If the list cannot be
read, a table of the usual regions stands in for the old guess (#2).

## 0.13.0

### A slow main no longer costs the turn

The main speech-to-text service used to get its full timeout (8 s)
before the fallback chain even started, so a slow cloud request cost
the timeout *plus* the fallback — long enough for Home Assistant to give
up: "Failed to write Transcript back to satellite: Connection lost", and
nothing happened for the user.

Now the first fallback stands by. A **local** first fallback (Kroko) is
asked in parallel straight away — it costs nothing and is usually done
long before the main. A **remote** one is only asked once the
**patience** has run out (*Settings → Transcription → For all services*,
default 2.5 s; 0 restores the old behaviour). Either way a slow main is
overtaken after the patience, not after its timeout. The overtaken
request keeps running and its answer is logged under the utterance, so
its slow tail still shows up in its statistics. A fallback that is also
a shadow is not asked twice.

Each service in the list now shows what it actually measured on your
utterances over the last seven days: **p50, p95, error rate**.

A hang-up by Home Assistant is logged with its timing ("closed the
connection 5100 ms after AudioStop") instead of a stray BrokenPipeError
traceback.

**Kroko's "closed without transcript" was mostly not an error**: the
server had answered with an empty transcript — it heard nothing — and
the one-shot client treated that as a failure. An empty answer is now an
answer. A genuine early close is retried once.

### Finding out whether Murdock or Home Assistant is slow

Murdock serves Wyoming, the web API and MQTT from one event loop, and it
reads the next audio chunk only after the previous event is handled —
so anything holding that loop makes Home Assistant's stream, and its
end-of-speech detection, run behind real time. A stream arriving at a
third of real time looks the same whether Murdock was stalled or the
satellite's link was slow. Now each session says which:

```
AudioStop from HA — 2.25s audio in 8.29s stream (27%), 225 chunks,
longest gap 1840ms, slowest chunk 0.4ms, loop lag 12ms
```

Below 80 % a warning names the side: a blocked loop, or audio that
arrived late. Any callback that holds the loop longer than 150 ms is
logged by name. The same figures are stored with each utterance and
shown in the recognition log, with an "audio late" badge.

Measures against stalls, whatever the numbers show:

- SQLite no longer syncs to disk on every commit (`synchronous=NORMAL`
  in WAL mode). On a VM disk — worst on a parity-protected array — one
  fsync can hold the loop for hundreds of milliseconds.
- Whisper detection, name correction and shadow log writes run off the
  loop.
- The silence abort no longer drops a turn while the stream is arriving
  at under 70 % of real time — an irreversible decision on patchy audio.
- `Describe` (Home Assistant's health check every ~30 s) is logged at
  debug level only.
- The startup log says the add-on's STT options are a seed only, and
  names the services actually in use.

### Integration 0.4.0: a connection sensor that means it

The proxy connection sensor flapped on a five-minute grid, off for 36 %
of one night while Murdock was working. One failed request decided it,
and two things made requests fail:

- **Stale keep-alive**: Murdock's web server closed idle connections
  after 5 s, Home Assistant's HTTP client reuses them for 15 s — a
  request in between hit a dead socket ("connection reset by peer").
  Murdock now keeps them for 75 s, and the integration retries once on a
  fresh connection.
- **mDNS**: `homeassistant.local` is resolved over mDNS from inside the
  Core container. Murdock now reports its add-on hostname
  (`http://9a87bc67-murdock:8099`), and the integration switches to it
  once it has answered there.

The sensor goes off only after three failed polls in a row (polled every
minute now), never while recognitions are arriving, and logs why.

Unique ids and device identifiers are keyed by the config entry instead
of the URL — migrated in place, entity ids unchanged — so a new address
no longer means new entities. Satellite devices are linked with
`via_device_id`; `via_device` stops working in Home Assistant 2027.8.

## 0.12.0

**The recognition log keeps the audio.** Every logged utterance — blocked
ones included — now keeps two recordings for as long as it is among the
newest few: what the microphone sent, and the copy the speech-to-text
service received. They play inline in the log and can be downloaded. A
wrong transcript has two possible causes, bad audio or a misreading
engine, and they are indistinguishable from the text alone; comparing
the recording against the transcript settles it.

How many utterances keep their audio is set in the log itself (20 by
default, roughly 200 kB each, 0 to store nothing). Older utterances drop
their recordings, and clearing the log clears them too.

**The Unknown tab is gone.** The recognition log filters by outcome, has
the same "assign to speaker" action, and now carries the audio as well.
Voice clustering and bulk assignment went with the tab.

## 0.11.1

**Transcripts came back with holes and missing endings** ("Schalte alle
Lich-") since 0.11. Home Assistant hands Murdock audio in chunks of about
10 ms, and 0.11 looked the main STT service up in the database on every
single one — around 700 SQLite queries per second of speech. On a small
VM that pushed the handler below real time; the add-on log showed 2.1 s
of audio arriving over a 5 s stream. The audio that could not be handed
over in time was lost before it reached Murdock, which also made normal
speech look whispered.

The settings the audio path needs are now read once when a session
starts, and the STT services are held in memory. A regression test
feeds 300 chunks through the real handler and fails on any query.

The AudioStop log line now reads e.g. `2.13s audio in 5.00s stream
(43%)`, so a stream that loses audio is visible at a glance.

## 0.11.0

**Speech-to-text engines are now services.** Every engine — a Wyoming
server, an OpenAI-compatible API, Voxtral, a Home Assistant STT entity —
is set up once under *Settings → Transcription* with its own name,
address, key, model and optional timeout. Switching the engine that
answers is one click; nothing has to be retyped.

Each service takes roles:

- **Main** — exactly one; it answers Home Assistant.
- **Fallbacks** — an ordered chain, tried when the main fails. When a
  service that needs the internet cannot even be reached, the remaining
  internet fallbacks are skipped and the chain goes straight to the
  local ones, so the offline fallback does not wait behind every dead
  cloud timeout. *Ask the fallbacks when the main heard nothing* (on by
  default) sends an empty answer down the chain as well; this replaces
  "let the shadow answer when the primary heard nothing".
- **Shadows** — any number, for benchmarking. They run only after the
  answer has gone out, strictly one at a time, and wait while another
  utterance is being transcribed, so they never slow the answer or skew
  each other's timings. The recognition log lists every shadow's
  transcript, time or error under the utterance.

A **Test** button checks a service with what is in the form: Wyoming
servers and Home Assistant are asked what they support (and whether your
language is among it); HTTP APIs get one second of silence, which is a
normal, billed request.

The **dual transcript is removed**. Existing settings are converted once
on first start: the backend becomes the main, the local fallback a
Wyoming fallback, the A/B shadow a shadow (and also a fallback if the
rescue was on). A stored-but-empty upstream address still means the
add-on's `upstream_uri`, as it always did. The add-on's STT options now
only seed the first service. Backups carry the services, keys included,
in `stt_services.json`.

## 0.10.4

**The transcription form had no Save button**, so the speech-to-text
backend could not be changed at all.

Folding the A/B shadow section away in 0.10.0 wrote its `</details>` at
the wrong nesting level: instead of closing at the end of that section
it closed thousands of characters later, inside the MQTT card. The
opening tag therefore swallowed the rest of the transcription form, an
entire other form, and part of the next card — taking the only submit
button with it. The tag *counts* balanced, which is why nothing
complained.

Two tests now cover this: one fails on a submit button inside a
collapsed `<details>`, and one on any `<details>` still open where a
form ends, which is the shape a mis-nested closing tag actually takes.

**The primary transcript was still being cut short.** 0.9.4 treated the
first transcript after AudioStop as final; 0.10.3 found the same
assumption in the one-shot helper. Both were still too generous: a
streaming recogniser has the tail of the utterance in its buffer when
the audio stops, and carries on emitting longer transcripts *after*
AudioStop. Taking the first of those produced "Fahre alle Rollladen der
gesam".

The newest transcript now wins, with the end of the stream inferred from
a short silence. The wait is only spent on a server that has already
shown itself to be streaming, by sending interim results while audio was
still flowing — a one-shot engine such as faster-whisper never pays it.

## 0.10.3

**The A/B shadow was cutting Wyoming transcripts short.**

0.9.4 fixed this for the streaming reader in the handler. The same
defect lived in the *other* place a Wyoming server is spoken to: the
one-shot helper behind the A/B shadow and the local fallback, which
returned the first Transcript it saw. A streaming recogniser sends one
per firmed-up word, so the shadow column read "wann Avengers Doomsday
rauskomm" where the cloud had "rauskommt?".

The protocol has no final flag to wait for, so the newest transcript is
kept and the end of the stream inferred from a short silence — long
enough not to cut a server off mid-sentence, short enough to stay
invisible on the fallback path. `transcript-stop` ends it immediately
where a server sends one, and `transcript-chunk` is ignored outright,
being partial by definition.

Only the shadow and the local fallback were affected. The primary
upstream path has been correct since 0.9.4.

## 0.10.2

**Telling you why the Home Assistant STT entity did not work.**

Three things have to line up — the entity id, Home Assistant's URL and
token, and a language the entity actually supports — and Home Assistant
answers a wrong combination with a bare 415 or 404 and no explanation.
A **Test entity** button now asks Home Assistant directly (`GET
/api/stt/{entity}`) and reports which part is missing, plus the
entity's own supported languages and whether the configured one is
among them. Like the upstream ping, it tests the address in the field
rather than the saved one.

## 0.10.1

**The integration was writing entity state from a worker thread.**
Reported from a live install: Home Assistant logged ten warnings in a
hundred minutes about a state write off the event loop — which it warns
can crash it or corrupt data — plus twelve exceptions inside one second
from the same dispatch.

The cause was a missing decorator. Home Assistant classifies a
dispatcher target through `HassJob`: a coroutine runs on the loop, a
function marked `@callback` runs on the loop, and **anything else is
treated as an executor job and run in a worker thread**. The three
`_handle_update` handlers were plain functions, so every speaker update
wrote state from the wrong thread, once per entity — which is exactly
the twelve-in-a-second burst. They are now `@callback`, and they check
the entity is still attached before writing, since a dispatch can land
while one is being torn down.

A test parses the integration and fails on any dispatch handler that is
not a callback. It has to parse rather than import: the integration
needs Home Assistant, which the test image deliberately does not carry.

**Home Assistant Cloud transcription is now usable.** It is not a
Wyoming service and has no API of its own, so it could not be reached
the way the other backends are — but it is an ordinary `stt.*` entity,
and Home Assistant exposes every such entity over `POST
/api/stt/{entity_id}`, the endpoint its own frontend uses. A new **Home
Assistant STT entity** backend speaks it, which also opens up every
other STT entity in the instance. Pointing it at Murdock's own entity is
refused: the request would come straight back here.

## 0.10.0

**The interface, rearranged around what you came to do.**

- **A new Overview opens the app**, with four counts and a setup
  checklist ordered by dependency rather than importance — a
  transcription backend is useless without a speaker to recognise, and a
  speaker is useless if nothing reaches Home Assistant. Somebody working
  down the list never hits a step that cannot succeed yet, and a thin
  profile is named rather than left to guess at. The checklist
  disappears once every step is ticked.
- **The recognition log states what happened in a sentence** — "Jonas
  was closest, but not close enough (0.32 against 0.30)" — and keeps
  `d=`, `th=`, `verify=` and the request breakdown behind a collapsed
  *Details*. Satellites read as their room name, with the entity id on
  hover.
- **One detail area per speaker** instead of five buttons competing for
  the row. Opening it goes straight to the samples, because that is what
  people come for.
- **Collapsible settings cards work again.** They target direct children
  of the settings tab, and the cards moved inside group containers some
  releases ago, so the selector had quietly stopped matching anything and
  every card rendered expanded. The first card of each group is open now
  and the rest are folded, per group rather than per page.
- **The A/B shadow engine is folded away** — nine fields you configure
  once while comparing engines and then never look at again.

Two labels were missing outright: `uncertain-forwarded` had been
rendering as its own raw key in the log, and the outcomes added in 0.9.5
had never been given any. A test now derives the expected set from the
`OUTCOME_` constants and checks that both locales define the same keys,
which immediately turned up a German string written into the English
block, overwriting it.

**Also in this release**

- **Cancel phrases** and a **silence abort**: a turn nobody started ends
  by itself, and a phrase like "Abbruch" drops one that should never
  have begun. Neither can shorten the recording — Home Assistant decides
  that — but both skip the transcript, the conversation agent and the
  spoken reply.

## 0.9.5

**A polish release: false wakes, and the parts of the UI that made you
work to read them.**

*Rejecting what wasn't a person*

- **The liveness bar now rises with the room.** Media tightening
  existed, but it only ever moved the *verify* threshold — which decides
  who spoke, not whether anyone did. That was backwards: a playing TV is
  exactly the moment a marginal liveness score is most likely to *be*
  the TV. The media context is also computed once per utterance now
  instead of twice.
- **Cancel phrases** drop a turn the wake word should never have
  started — a phone call, the television. Matching is deliberately
  narrow: the phrase must *lead* the utterance, so "kein Abbruch nötig"
  stays a normal request, and phonetic comparison catches a mangled
  "Abruch". Where the upstream sends interim results it is caught
  mid-sentence, before the command it was never meant to carry gets
  acted on. Off until configured.

*Reading the interface*

- **Satellites can be named.** The existing active-satellite automation
  may send a `name`; it is persisted, so a room stays named across
  restarts and before it next speaks.
- **The 2-D map is cached.** It re-embedded every stored sample on every
  view, which is why opening it felt like running a fresh enrolment. The
  cache is keyed on a fingerprint of the enrolment data rather than a
  manual invalidation hook, so no future code path can forget to clear
  it.
- **Speakers show their whisper profile** — whether they have a whisper
  voiceprint, or how many whispered samples are still missing.

*Swapped out*

- **Emotion detection is gone.** It cost 706 ms per utterance against a
  total answer time of ~340 ms, needed a 356 MB opt-in model, and
  classified a mood rather than anything an automation could act on.
- **Voice style takes its place**, and costs nothing: the whisper
  detector already measures the level, so quiet / normal / animated /
  whispered comes free. It is judged against a running median of *that
  satellite's own* recent utterances, because "loud" has no absolute
  meaning across microphones and rooms — a satellite calibrates itself
  within a handful of turns and needs no configuration. Published as
  `sensor.murdock_voice_style` and in the recognition event.

The `emotion` columns stay in the database: dropping one in SQLite means
rebuilding the table, and an old database is still readable with them
present. Nothing writes them any more.

## 0.9.4

**A streaming upstream had its transcripts cut off mid-word.**

"Was ist die Hauptstadt von Niedersach". "Und wann findet die Maker-Fähr
in Han". "Wir müssen nochmal einen Latenzte". Every utterance truncated
at the end, while the cloud shadow on the same audio returned the full
sentence.

The reader took the *first* Transcript event from upstream and hung up.
A one-shot engine sends exactly one, after AudioStop, so that was
indistinguishable from correct. A streaming recogniser sends one every
time it firms up another word — and the first of those is the beginning
of the sentence, captured while the user is still speaking.

A Transcript now only counts as final once AudioStop has gone upstream.
Earlier ones are kept as the best-so-far and used when a session ends
without a final result, so a dropped connection degrades to a partial
answer rather than to none — which is also why an empty final no longer
erases a good interim.

## 0.9.3

**Murdock now measures the stretch a user actually waits for.**

A pipeline trace showed 6.95 s between Home Assistant's last audio chunk
and the transcript coming back, while Murdock's own log reported a 0 ms
primary, an 847 ms rescue and a 137 ms verify. Those are not
contradictory — the request breakdown only ever covered the request, so
everything around it was invisible, and no amount of reading the log
could locate the gap.

Two figures are now recorded with every event and shown in the
recognition log:

- **`answer`** — from the last audio chunk to the transcript going back.
  This is the number the person waiting experiences.
- **`gate`** — the share of it spent before the embedder runs: resample,
  whisper detection, liveness, extraction, media tightening.

`answer` minus `gate` minus the engine's own time is what is left to
explain, and it is now a subtraction rather than a guess.

## 0.9.2

**"Ping upstream" now tests the address in the field**, not the one
already stored.

Sitting the button directly under the input in 0.9.1 made it look like a
test of what you typed, while it still dialled the saved value. Entering
a new host and pressing it reported a failure against the *old* address
— which reads as "the field is being ignored", and was reported exactly
that way.

The endpoint takes an optional URI to test instead of the stored one,
normalising a bare `host:port` the same way saving does. Nothing is
persisted by a ping, so a successful test of an unsaved address now says
so rather than leaving the opposite impression.

## 0.9.1

**The Wyoming upstream URI is now next to the backend that needs it.**

Selecting "Upstream (Wyoming)" as the STT backend left no visible way to
say *which* server: the URI field had been left behind in a collapsed
advanced block inside the Speaker recognition group when the settings
page was reorganised, a tab away from the selector. Reported by a user
setting up a local Kroko container.

It now sits directly under the backend picker, appears only in upstream
mode — the way the Voxtral and OpenAI fields already did — and brings
its own "Ping upstream" button. The normalised value is echoed back
after saving, so a bare `host:port` visibly becomes `tcp://host:port`.

## 0.9.0

**The shadow engine can now answer when the primary heard nothing.**

A transducer such as Parakeet that is unsure returns an empty transcript
rather than guessing. That is the honest behaviour and the reason its
latency is bounded — but it is useless to the person waiting, and until
now Home Assistant got the empty result even though a second engine was
already transcribing the same audio for the A/B comparison.

Where the primary comes back empty, the shadow's transcript is used
instead. The cost is paid only in that case, which is precisely where
there is nothing left to lose: the alternative is a failed interaction.
A shadow that also heard nothing changes nothing — two engines agreeing
on silence is an answer — and a failing shadow never costs the
utterance.

The recognition log records which engine actually answered, so a fast
local primary that leans on the cloud too often stays visible rather
than quietly becoming a proxy.

On by default where a shadow engine is configured; off does what it
always did.

## 0.8.9

**A running air conditioner made ordinary speech read as whispering.**
Reported from a real install at score 0.78, and reproducible: the same
voiced utterance scores 0.01 in a quiet room and 0.69 with steady
broadband noise underneath — over the 0.62 bar.

Two causes, both in the frame selection rather than the acoustics:

- The silence floor was **absolute** (RMS 0.004), and a fan or air
  conditioner sits above it. Its frames counted as active, and having no
  periodicity they dragged the voiced ratio down. The activity bar is
  now lifted relative to *this clip's* own room tone, so the noise never
  gets a vote.
- The voiced ratio was a **plain frame count**, so a long tail of quiet
  frames that only just cleared the bar could outvote a few loud voiced
  syllables. It is now energy-weighted: the question is what share of
  the speech is voiced, not what share of the frames.

The bar is capped at half the loudest frame so a quiet whisper in a loud
room is still judged. Scoring it 0 would read as "definitely not
whispering" when the truth is "could not tell" — and the absolute floor
still wins underneath, or a clip of pure room tone would judge itself.

Across noise levels from a quiet room to a very loud one, speech now
scores 0.00 and whispering 0.69–1.00.

## 0.8.8

**The language hint is normalised, and there is a fallback when Home
Assistant sends none.** Both failures produce the same symptom, and it
is a nasty one: a German utterance comes back as fluent English
nonsense rather than as an error, because a transcription endpoint that
cannot place the language does not complain — it guesses, and nearly
all of them guess English.

- Home Assistant forwards whatever the pipeline is configured with,
  commonly a full tag like `de-DE`. OpenAI documents ISO-639-1, and a
  local Parakeet server that cannot match the tag falls back to its own
  default. Tags are now reduced to their primary subtag where the
  request is built, so every caller gets the guarantee.
- A new **STT language** setting fills in when Home Assistant sends no
  language at all. Default `de`; empty means "let the endpoint decide",
  and the backend logs a warning when it comes to that.

Verified against a real `parakeet-tdt-0.6b-v3` ONNX server: `de-DE` and
an absent hint both arrive as `language=de`, where an unset hint had the
server logging `language=en`.

## 0.8.7

**Transcript latency.** Speaker verification was never the slow part —
it runs in 70–150 ms — but the cloud transcript could take anywhere from
0.8 to 9 seconds, and nothing in the log could say why.

- **The language hint was being dropped on the OpenRouter path.** Home
  Assistant sends it and the multipart branch honoured it, but the
  OpenRouter JSON body was built without it, so the primary engine
  re-detected the language on every single utterance.
- **No temperature was ever sent.** That leaves Whisper's fallback
  cascade live: when its own compression-ratio and log-prob checks fail
  it re-decodes the whole clip at 0.2 through 1.0 — up to six full
  passes. It is now pinned to 0. This is the shape of the multi-second
  outliers on otherwise sub-second audio, and it matches the A/B log,
  where the slow transcripts are the ones the two engines disagree
  about.
- **The request is timed as TTFB plus body download**, not one number,
  and the breakdown is persisted with the event and shown in the
  recognition log. "The model thought hard" and "the upload crawled" are
  now different-looking problems. Recorded on failure too.
- **Audio is conditioned before upload**: leading and trailing silence
  trimmed, level normalised. Models hallucinate in silence and the
  invented text is what trips the re-decode. Only the ends are trimmed —
  splicing internal pauses risks clipped word onsets. A VAD that finds
  only a sliver of speech is distrusted outright, because Silero
  under-detects whispering.
- **The request timeout is configurable**, defaulting to 8 s instead of
  the hard-coded 30 s that let a stalled provider hold the assistant for
  half a minute. The existing local Wyoming fallback covers the expiry.

The speaker embedding is unaffected by any of this: it is computed from
the untouched audio, and fbank does its own per-utterance mean
normalisation.

## 0.8.6

**Whispering now leaves Murdock.** The detector has been reporting a
score since 0.8.5, but nothing outside the web UI could see it, and
assigning a whispered clip to a speaker filed it as normal speech —
quietly degrading that speaker's ordinary voiceprint.

- **Assignment respects the speaking style.** A clip assigned from
  *Unknown* or the recognition log is filed under the style it was
  *spoken* in, decided from the clip's own whisper score. A whispered
  clip lands in the whisper profile and leaves the normal voiceprint
  alone. The dialog can still override it explicitly.
- **The samples list badges whispered samples** with `geflüstert`, so a
  whisper profile can be curated without playing every clip. The samples
  API had been dropping the style column outright; it is now part of the
  response.
- **MQTT gains `binary_sensor.murdock_whispering` and
  `sensor.murdock_whisper_score`**, both auto-discovered under the
  existing Murdock device.
- **The HA integration (0.3.0) gains a per-satellite whisper sensor**,
  whisper attributes on the speaker sensor, and a prompt line telling
  the conversation agent to answer quietly — and explicitly not to read
  whispering as an instruction to keep something secret.

Whispering is reported even when the speaker is `unbekannt`: answering
more quietly does not depend on knowing who asked.

## 0.8.5

**Fixes a regression in 0.8.4 that emptied the recognition log.** A
search-and-replace in the 0.8.4 multi-speaker work put a publish-only
keyword into the call that writes the audit row. Every insert raised
TypeError, the handler swallowed it at debug level, and no utterance has
been logged since. Two changes so this cannot repeat quietly:

- the argument is now real — the speaker roster is persisted with the
  event and shown in the log;
- a failed audit write logs at **warning** level. A swallowed failure
  here is indistinguishable from "nothing is happening", which is exactly
  how it went unnoticed for a release.
- New regression tests exercise the handler's call against a real store,
  including a signature check that every forwarded keyword is accepted.
  Nothing covered that seam before.

**The whisper score is visible.** The detector always produced a number;
only a yes/no reached the UI. Now:

- the recognition log shows it — highlighted when over the threshold
  (`geflüstert 0.87`), muted when measured but under it (`Flüstern 0.41`),
  which is what makes the threshold tunable;
- unknown samples carry it too, so a quiet rejected clip is explainable;
- both are also in `GET /api/recognition` and `GET /api/unknown`.

**Whisper voice profiles.** Speakers can now be recognised *while
whispering*. Enrollment has a speaking-style selector; whispered samples
build a second voiceprint.

- Whispered samples **never** enter the normal voiceprint or the
  per-satellite profiles — averaging in a voice with no pitch would make
  ordinary recognition worse for everyone.
- The whisper centroid is only consulted when the detector says the
  utterance was whispered, and the threshold is unchanged. Someone who
  never enrolled a whisper still comes back as unknown, so this stays a
  recognition feature rather than a way past the gate.
- Two whispered samples are enough (whispering varies less than normal
  speech); below that no profile is built.

## 0.8.4

**Profile health.** The Speakers tab now says what would concretely make
recognition better, instead of leaving you to interpret quality scores:
too few samples, poor recording quality, a satellite the speaker uses
often but has no samples from (so no per-satellite profile can be built),
matches passing only just, or a profile drifting worse over time. Every
finding carries the numbers behind it. An empty panel is the normal
state — advice that always has something to say gets ignored.


**Whisper detection (experimental).** Whispering has no vocal-fold
vibration, so there is no fundamental frequency and no harmonic
structure — a far cleaner signal than most voice properties. The detector
scores harmonicity, zero-crossing rate and spectral tilt; loudness only
refines, never decides, so a distant quiet speaker is not mistaken for a
whisper.

- It runs **before** the gates on purpose: whispered speech is quiet and
  spectrally flat, exactly what the TV/playback liveness heuristic and
  early reject throw away. Both are skipped for a detected whisper —
  otherwise Murdock would discard precisely the utterances the feature
  exists to notice.
- The flag travels in the recognition event (`whisper: true`) and is
  marked in the recognition log, so the threshold can be tuned against
  real recordings.
- **Never used to relax verification.** Whispering does wreck speaker
  embeddings, so a whispered command usually comes back as "unknown" —
  that is deliberate. Treating a whisper as proof of identity would turn
  the feature into a way past the gate.

**Emotion detection now actually works.** It was announced but shipped
without a model, and — worse — the classifier papered over the mismatch
by inventing label names like `class_44737`. Both are fixed:

- emotion2vec+ base publishes its ONNX as a **feature extractor**
  (frame-level 768-dim output); the 9-class head ships separately as a
  small binary. The classifier now mean-pools the frames and applies that
  head, which is what upstream does.
- A shape mismatch with no usable head raises instead of guessing. A
  confidently wrong emotion is worse than an absent one.
- `DOWNLOAD_EMOTION_MODEL=1 scripts/download_models.sh` fetches both
  files (~356 MB, opt-in, never part of the required set). The head is
  validated by exact size, and the ONNX is deleted if the head is missing
  — the extractor alone cannot classify anything.

**Multiple speakers per utterance.** Extraction already scored every
speech region against the enrolled speakers to pick the dominant one, and
threw the rest away. The full roster (name + speaking seconds, longest
first) now travels in the event as `speakers` whenever more than one
known voice was heard. The gate still follows the dominant speaker.

## 0.8.3

**Automatic name correction** — the feature the vocabulary should have been
powering all along. Murdock knows exactly which entity names exist; it now
maps misheard spans onto them instead of only trying to bias the engine up
front.

```
"schalte das Bad-Lightstrip ein"  →  "schalte das Bett-Lightstrip ein"
```

- Candidates are indexed by **Kölner Phonetik**. German mishearings are
  phonetic — "Bad" and "Bett" both encode to `12` — and plain edit distance
  ranks exactly those pairs far apart. Phonetics may propose, never decide:
  only the entity list knows which spelling you actually own.
- Scoring blends sequence similarity, character-trigram overlap and a
  phonetic-match bonus. Two ways in: the normal similarity floor (0.82), or
  a floor 0.10 lower when the phonetic codes are identical.
- **The margin decides ties.** The winner must lead the runner-up clearly
  (0.10), so two equally plausible entities are never resolved by coin
  flip — same discipline as the speaker margin gate.
- Never touches already-valid names, spans under four characters, or common
  German words. Runs *after* the explicit dictionary, so your rules win.
- Works with **every** STT backend, and the result is plain text, so HA's
  local intent matching improves rather than breaks.
- Under 50 ms with 400 entities (trigram overlap blocks non-contenders
  before the expensive comparison).
- Default off, under *Settings → Transcription → STT backend*.

**Recurring corrections become rules.** Every applied correction is
counted; frequent ones appear under *Recurring corrections* with a *Make it
a rule* button that writes an exact dictionary entry and enables that tier.
Deliberately a click, not an automatism.

**The bias prompt, demoted to what it is.** It only ever reached
OpenAI-compatible non-OpenRouter backends — never the default Wyoming
upstream, never Voxtral — so on a normal install the mirrored vocabulary
did nothing. The UI now says so when the active backend ignores the prompt,
and the 25 terms are **curatable**: mirrored terms are clickable chips
(filled = sent), your own terms are separate red chips with add/remove, a
counter shows what is in play, and *Automatic selection* returns to the
default first-25.

**HACS support.** The integration installs as a HACS custom repository:
`hacs.json`, `info.md`, entity icons (`icons.json`), and brand assets at
the sizes `home-assistant/brands` specifies. A new `validate` workflow runs
`hassfest` and the HACS action on every push — it immediately caught a URL
in a config-flow string and the missing brand directory, both fixed.

**Experimental tab.** Unproven features moved out of the settings page;
emotion detection lives there now.

248 tests green.

## 0.8.2

**The settings page is navigable again.** It had grown to twelve cards on
one endless scroll. Now four groups — *Recognition*, *Transcription*,
*Home Assistant*, *System* — switched by pills at the top, with the chosen
group remembered across reloads. Inside the recognition card the everyday
knobs (threshold, margin gate, require-match, passthrough, auto-enroll,
unknown logging) stay visible; the rest moved into three folded
*Advanced* blocks: noise & multiple voices, per-satellite profiles & early
reject, upstream & languages. Nothing was removed and no field changed
form, so every setting saves exactly as before — including from a
collapsed block.

**STT A/B comparison now shows speed.** Each engine's wall-clock time
appears as a badge next to its transcript, the slower of the two is
highlighted, and the shadow line spells out the delta ("1.71s faster").
Comparing wording was only half the question — this answers whether the
better transcript is worth its latency.

- `recognition_events` gained `transcript_ms` and `shadow_ms`; both are
  exposed by `GET /api/recognition` (along with `weight` and `margin`).
- Note on reading the numbers: in **upstream** mode the primary streams
  while the audio is still arriving, so its figure is the remaining wait
  and understates the engine's own work. Cloud backends and the shadow
  always transcribe the finished buffer, so those are full request times.


**See the mirrored vocabulary.** The terms the HA integration contributes
were invisible: the Web UI only showed the manual list, and the prompt
that actually reaches the STT engine wasn't exposed anywhere. New panel
under *Settings → STT backend → Transcript quality*:

- every mirrored term as a chip, with the ones **beyond the 25-term cap**
  greyed out — the cap was silently dropping terms before
- snapshot version, entity/term counts and push time
- the **effective prompt**, i.e. manual terms plus capped HA terms exactly
  as sent (or a note when the vocabulary tier is switched off)

`GET /api/vocabulary` gained `terms` (full list), `term_cap`,
`effective_prompt` and `effective_enabled` to back it.

## 0.8.1

Makes the 0.8.0 integration actually work on a token-free (MQTT) setup —
0.8.0's integration could not see recognitions there at all, and even on
the REST path the speaker arrived one turn late. **Update both the add-on
and the integration** (0.2.0, attached to the release).

**Integration 0.2.0 — the MQTT path now works, and the speaker arrives in
time.** Two defects that together made the integration useless on the
recommended setup:

- **MQTT recognitions never reached the integration.** Murdock publishes
  them to `<prefix>/event/recognition`, but an MQTT message is *not* a
  Home Assistant event — the integration only listened on the event bus,
  which is fed by the *legacy* REST/token push. Anyone on the
  recommended, token-free MQTT setup saw `unbekannt` forever. The
  integration now subscribes to the topic as well (prefix configurable,
  blank disables it); running both paths is fine, duplicates are dropped
  by satellite + timestamp.
- **The speaker lost a race it could not win.** Home Assistant starts the
  intent stage — where the agent's prompt is built — within a millisecond
  of receiving the transcript, but Murdock published the recognition
  *after* answering. Even a perfectly delivered event arrived too late
  for the turn that caused it. The match path now publishes and **waits**
  (1 s cap) before answering the satellite, costing a few milliseconds on
  a local network. Emotion, classified after the response, only sends a
  second event when there is an emotion to add.
- New `sensor.murdock_delivery_path` diagnostic shows which transports are
  live (`mqtt+event`, `event (waiting)`, …) — the first thing to check
  when the speaker stays unknown.

**Integration fix 0.1.1 — vocabulary mirroring crashed on HA 2026.7+.**
`RegistryEntry.aliases` became `list[str | ComputedNameType]`, where the
`COMPUTED_NAME` sentinel stands for the computed full entity name and is
only expanded by `async_get_entity_aliases()`. Sorting the raw list threw
`TypeError: '<' not supported between instances of 'str' and
'ComputedNameType'` and, because the initial push was awaited during
setup, took the **whole integration** down with it — no speaker, no LLM
API, no sensors.

- Aliases are now resolved through the official helper, with a fallback
  for older cores where `aliases` is still a plain `set[str]`.
- Vocabulary mirroring is strictly best-effort: per-entity failures are
  skipped, `async_push()` never raises, and a mirror that fails to start
  no longer fails the config entry. The speaker path is the reason this
  integration exists; vocabulary is an enhancement.
- New `scripts/verify_integration_api.py` checks every Home Assistant API
  the integration touches (30 assertions, all modules imported) against a
  real HA install. The repo's pytest suite can't cover
  `custom_components/` — HA needs Python 3.14, the add-on image is on
  3.11 — so this closes that gap. Verified green on HA 2026.7.4.

**Sidecar mode for ambiguity markers** — the `[oder: …]` markers from the
correction dictionary and the dual transcript no longer have to live in
the transcript. New setting under *Settings → Speaker context*:

- `inline` (default, unchanged) — markers stay in the text.
- `sidecar` — the transcript stays clean and the ambiguities travel in
  the recognition event's new `ambiguities` field. The HA integration
  turns them into a `Transkript-Hinweis` prompt line. This is the
  combination that was previously impossible: hints for the LLM *and*
  working local intent matching.
- `clean` — drop the markers entirely.
- `auto` — sidecar when an event sink (MQTT or HA REST) is wired,
  otherwise inline, so hints are never silently lost.

**Decide before marking.** Before an ambiguity is passed on, it's checked
against the mirrored vocabulary: if exactly one of the two readings is a
real entity name, that reading wins outright and no hint is emitted —
"Bad-Lightstrip [oder: Bed-Lightstrip]" simply becomes "Bed-Lightstrip"
when that's the entity you actually own. Only genuine ambiguity (both or
neither known) reaches the agent.

- The paths that publish the event before the transcript exists (early
  match, unknown-forwarded) fire one additional event carrying the hints;
  with no hints there's no second event, so the common case is unchanged.
- 21 new tests (197 total).

## 0.8.0

**New: a Home Assistant custom integration** (`custom_components/murdock`,
version 0.1.0) — the speaker now reaches your conversation agent *per
turn* instead of once per conversation. Ships alongside the add-on;
MQTT, REST and the token path all keep working exactly as before, the
integration is purely additive.

- **LLM API "Murdock"** — enable it under *Settings → Voice assistants →
  your agent → LLM APIs*. Contributes one line to every turn:
  `Sprecher: Jonas (Konfidenz 0.94, Satellit Wohnzimmer)`. The line is
  never omitted — an unknown or ambiguous voice says so explicitly, so
  the agent can't quietly assume the main user. Home Assistant rebuilds
  the prompt on every turn, which is what makes this reliable where
  `extra_system_prompt` went stale mid-conversation.
- **Explicit satellite mapping** — each Murdock satellite ID is assigned
  to its `assist_satellite` entity in the config flow; resolution is
  device hit first, then area. Never guessed: a wrong mapping would mean
  right speaker, wrong room.
- **Vocabulary mirroring** — entity, area and floor names (including
  aliases) of *exposed* entities are pushed to Murdock with a 5 s
  debounce and feed the STT bias prompt. Murdock stores each push as a
  versioned snapshot and keeps using the last one when HA is
  unreachable — source, not dependency.
- **Entities** — `sensor.murdock_<satellite>_speaker` (with confidence,
  distance, nearest speaker, margin, weight, role) plus proxy
  diagnostics: connection, last recognition, vocabulary version.
- **Public helper** `async_get_speaker(hass, device_id=…)` for other
  integrations, so speaker attribution can bypass the model entirely.

**Margin gate** (off by default) — a match is only trusted when the
second-best speaker is a minimum distance behind. Two voices that are
plausibly the same now yield `unsicher` instead of a coin flip, both in
the prompt line and the sensor. Configurable globally and per satellite.

**Recognition events are now complete and honest** — the payload gained
`nearest_distance`, `weight`, `margin`, `uncertain`, `reason` and
`timestamp`, and it fires on **every** utterance including
non-recognitions (`speaker: null`). Previously a blocked or unrecognised
utterance left the last speaker standing.

- Breaking for hand-written automations: on non-recognition `speaker` is
  now `null` with the sentinel moved to `reason` (`unknown`, `uncertain`,
  `tv-noise`, `early-reject`, `short`, `no-speakers`, `embed-failed`).
  MQTT sensor states are unchanged.
- New endpoints for the integration: `GET /api/version`,
  `GET /api/satellites`, `GET /api/state`, `POST`/`GET /api/vocabulary`.
- `recognition_events` records the speaker weight and margin, so "why
  didn't that rule fire" stays answerable later.
- 24 new tests (176 total).

**Installing the integration:** copy `custom_components/murdock` into
your HA `/config/custom_components/` (or unpack the ZIP attached to the
GitHub release), restart HA, then add *Murdock* under Devices &
Services. The integration talks to Murdock's REST API, so the add-on
needs its Web UI port reachable: *Murdock add-on → Configuration →
Network* → set `8099` and restart the add-on. Ingress alone is not
enough.

## 0.7.0

Transcript quality tiers — three independently toggleable weapons
against systematic STT misrecognitions (all default off, under
*Settings → STT backend → Transcript quality*):

- **Custom vocabulary** — your terms ("Fehenlichter, Bed-Lightstrip")
  are sent to whisper-family cloud backends as context, so custom names
  are recognised at the source. Automatically skipped where the field
  isn't supported (Voxtral, OpenRouter) — never risks a failed request.
- **Correction dictionary** — one entry per line:
  `fehlende Lichter -> Fehenlichter` replaces deterministically (keeps
  HA's local intent matching working), `Bad-Lightstrip ~> Bed-Lightstrip`
  annotates with `[oder: …]` for an LLM agent. Case-insensitive,
  word-boundary matching, `#` comments, longer phrases win.
- **Dual transcript** — requires a configured shadow engine: the shadow
  runs blocking in parallel and both readings are merged, marking real
  disagreements inline as `primary [oder: shadow]` (shadow-only words as
  `[oder zusätzlich: …]`). Casing/punctuation never fake a disagreement;
  the shadow is capped at 6 s, then the primary answers alone; the
  result is reused for the recognition log (no double transcription).
  The dictionary applies to both sides *before* the merge. LLM-only —
  breaks rigid intent matching.

## 0.6.2

- **Shadow STT: full settings parity** — the A/B shadow engine now has
  its own Mistral API key (empty = fall back to the primary key, as
  before). Every shadow backend is thereby fully independently
  configurable: Wyoming (own URI), Voxtral (own model + own key),
  OpenAI-compatible (own base URL + key + model) — e.g. for a second
  account or billing separation.

## 0.6.1

- **OpenRouter support** in the OpenAI-compatible STT backend. OpenRouter
  offers `whisper-large-v3-turbo` and routes to Groq's fast inference —
  usable without a Groq account. Their endpoint deviates from the OpenAI
  shape (JSON body with base64 audio, provider-prefixed model slugs, API
  root under `/api`); Murdock now detects `openrouter.ai` in the base URL
  and adapts automatically. Preset: base URL `https://openrouter.ai`,
  model `openai/whisper-large-v3-turbo` (note the prefix). All other
  endpoints keep the standard multipart format.

## 0.6.0

Pluggable STT — pick, fall back, and A/B-test your transcription engine.

- **OpenAI-compatible backend** — new `stt_backend` option "openai"
  talks to any `/v1/audio/transcriptions` endpoint: OpenAI
  (`https://api.openai.com` + `gpt-4o-transcribe`), Groq
  (`https://api.groq.com/openai` + `whisper-large-v3-turbo`) or a local
  OpenAI-compatible server such as speaches (empty API key allowed).
- **Voxtral model selectable** — switch e.g. to `voxtral-small-latest`
  (more accurate than mini) straight from the UI or add-on options.
- **Local fallback (opt-in)** — when the cloud STT fails (internet down,
  provider outage), the buffered audio is transcribed one-shot over the
  Wyoming upstream instead of returning an empty transcript.
- **A/B shadow engine** — transcribe every utterance with a *second*
  engine in the background (another Wyoming server, another Voxtral
  model, or another OpenAI-compatible endpoint). Never returned to Home
  Assistant and adds zero latency — the shadow transcript appears next
  to the primary one in the recognition log with differences
  highlighted, so you can compare engines on your real commands before
  switching.
- Backends now signal failures explicitly instead of silently returning
  an empty transcript (which the fallback builds on).

## 0.5.2

- **Clarified speaker-context modes** — MQTT was never switched off by
  the delivery mode (the mode only controls the transcript hand-off),
  but the old option label "MQTT / system prompt" suggested otherwise.
  Modes are now labelled "Transcript untouched (via system prompt)" and
  "Augment transcript"; the UI, README and wiki state explicitly that
  the MQTT sensor entities keep publishing in both modes whenever MQTT
  is enabled. Labels/docs only — no behaviour change.

## 0.5.1

- **Speaker context delivery mode** — a dropdown under *Settings →
  Speaker context to the conversation agent* picks how the recognised
  speaker reaches your agent:
  - **MQTT / system prompt** (default): transcript untouched, speaker via
    sensors; HA's local intent matching keeps working.
  - **Transcript augmentation**: inject the recognition context straight
    into the returned transcript (known/unknown templates with
    `{{ speaker }}`, `{{ role }}`, `{{ confidence }}`, `{{ nearest }}`, …)
    so it's fresh on every utterance with no MQTT and no system-prompt
    cache staleness — at the cost of HA's local intent matching, so it's
    for LLM-driven setups.

  Each mode is explained inline in the UI and on the new
  [Speaker Context](https://github.com/BobMcGlobus/Murdock/wiki/Speaker-Context)
  wiki page. The dropdown leaves room for a future third mode.

## 0.5.0

Smarter gating: microphone-aware profiles, per-speaker thresholds, and
an opt-in early reject.

- **Per-satellite voice profiles** — an extra voiceprint per (speaker,
  satellite) built from same-mic samples (≥3 tagged); verification
  scores against the better of global/same-mic. Removes systematic
  microphone bias between satellites (e.g. fewer mics, no beamforming).
  Auto-maintained on enroll, auto-enroll and sample deletion. Default on.
- **Adaptive per-speaker thresholds** — each speaker's gate derives from
  their own genuine/impostor score distributions, recomputed on every
  calibration refit and bounded to ±0.08 around the global threshold.
  Per-satellite overrides keep applying as a delta on top; media
  tightening still subtracts. Values are shown in the calibration card.
  Default on.
- **Early reject (opt-in, default off)** — after ~1.5 s of clean voice,
  sessions catastrophically far from every profile (distance ≥ threshold
  + margin, default 0.25) are dropped: STT forwarding stops immediately
  (no CPU wasted, unknown audio stops leaving the house on cloud STT)
  and the satellite gets its empty transcript instantly at stream end.
  Media playing in the room (MQTT context) halves the margin. Rejected
  audio still lands in Unknown voices for one-click training. New
  recognition-log outcome "blocked-early-reject".
- **Default change:** "Require speaker match" is now OFF by default —
  the hard gate made fresh installs unusable before any speakers were
  enrolled. Existing installs keep their stored setting. Combine with
  early reject to drop TV/radio while unknown humans still pass.

## 0.4.1

- **Logo** — Murdock has a face: a crimson devil-horned head with a
  voice-waveform inside (a nod to the namesake — Daredevil perceives
  through sound, Murdock identifies through it). Shows as the add-on
  icon/logo in the store, as the Web UI favicon and next to the header
  wordmark. Geometry lives in `scripts/gen_logo.py`.
- **CI** — workflows moved to Node 24 actions (checkout v5,
  setup-python v6, `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24`) ahead of
  GitHub's 2026-06-16 flag day.

## 0.4.0

Diagnostics and quality-of-life.

- **Voice map** — 2-D PCA projection of the whole embedding space in the
  Speakers tab: one color per speaker, rings for centroids, gray crosses
  for unknown samples. **Click any point** to play it, delete it, or
  (for unknowns) assign it to a speaker — the map re-renders after each
  action.
- **Speaker health** — per-speaker panel with each sample's drift from
  the centroid, age and quality, plus a quality trend (newest vs. oldest
  half). Drifted samples are flagged for pruning.
- **Threshold recommendation** — "Suggest from log" next to the verify
  threshold analyses the recognition log (match distances vs.
  blocked/unknown distances) and proposes an empirically grounded
  threshold, with a one-click Apply. Warns when the distributions
  overlap.
- **Full backup** — the backup ZIP now includes all settings
  (thresholds, MQTT/HA config, media matrix, calibration parameters).
  Restore re-applies everything live, no restart needed. Note: the
  archive contains your configured credentials — store it safely.
- **Collapsible settings** — every settings card folds to its heading;
  state is remembered per card.
- New [project wiki](https://github.com/BobMcGlobus/Murdock/wiki) with
  installation, MQTT, training, tuning, backup and architecture guides.

## 0.3.0

Satellite identity and media-aware gating.

- **Satellite identification over MQTT** — HA's pipeline never tells the
  STT stage which device is speaking, so per-satellite features stayed
  dark. A small HA automation now publishes the active satellite (and its
  room) on `murdock/active_satellite` when it starts listening; Murdock
  attributes the recognition to it. The Web UI generates the automation
  (MQTT → Satellite identification).
- **Media context, one automation for all** — a single HA automation
  publishes every TV/radio/speaker's playing-state + room to
  `murdock/context/media/<entity>`. Murdock tightens the threshold when
  something plays in the active satellite's room (MQTT → Media context).
- **Per-satellite × per-source restriction matrix** — set how much each
  media source tightens each satellite while playing (living-room TV
  restricts the living-room satellite strongly; a bedroom radio not at
  all). The strongest playing source wins; an explicit `0` disables a
  source. New "Media restrictions" card in the settings tab.
- Browser cache-busting for CSS/JS so add-on updates no longer leave a
  stale UI (no more "settings won't save / no translations" after an
  update). README brought fully up to date.

## 0.2.3

- **Clarify the "Test upstream" result** — it lists every language the
  *upstream* STT supports (often ~100 for Whisper), which looked like
  Murdock was advertising all of them. It now reads "Upstream supports N
  languages: …" with a note that Murdock only advertises the languages
  you configure. No functional change — the advertised-languages override
  was always respected (verified: with `de,en` set, Murdock's Wyoming
  Describe returns exactly `de, en`).

## 0.2.2

- **Satellite identification over MQTT** — HA's Assist pipeline doesn't
  pass the originating device to the STT stage, so `Transcribe.name`
  arrives empty and per-satellite features stayed dark. Murdock now
  subscribes to a `murdock/active_satellite` topic; a small HA automation
  (generated for you under **MQTT → Satellite identification**) publishes
  the active satellite's room when it starts listening, and Murdock
  attributes the recognition to it. The value is used only when fresh
  (≤ 30 s) and when no name came in over Wyoming, so a directly-connected
  satellite with its own name still wins. This lights up per-satellite
  thresholds and room-based TV context.

## 0.2.1

- **Fix stale UI after updates** — CSS/JS are now cache-busted with the
  running version (`?v=<version>`), so an add-on update no longer leaves
  the browser running old `app.js` / `i18n.js`. This was the cause of the
  MQTT settings appearing unsaved, the Test button doing nothing, and
  missing translations right after updating to 0.2.0. (After updating to
  this version, do one hard refresh — Ctrl/Cmd+Shift+R — to clear the
  pre-fix cache; subsequent updates refresh automatically.)

## 0.2.0

### Home Assistant integration
- **MQTT with auto-discovery (recommended)** — publishes recognition
  results over MQTT; entities appear automatically under a *Murdock*
  device, no token and no manual helpers. In the add-on the broker is
  auto-wired from the Mosquitto service (`services: mqtt:want`).
- **Token-free context push** — Home Assistant publishes TV state /
  presence onto retained `murdock/context/<room>/<key>` topics; Murdock
  subscribes and tightens its threshold while the TV is on. The HA REST +
  long-lived-token path is kept as a legacy option.

### Recognition quality
- **Adaptive target-speaker extraction** — multi-speaker utterances
  (target + TV, or a second person) are split per region; only the
  dominant enrolled speaker's regions are kept before verification, so a
  background voice no longer drags the embedding to "unknown". A
  fast-path skips single-region clips (no added latency).
- **Confidence calibration (Platt scaling)** — the confidence reported to
  HA is now a calibrated *probability that it's the same speaker*, fitted
  automatically from your enrolled samples and refitted in the background
  on enrollment changes.

### Training over the voice satellite
- Every utterance is captured to the **Unknown voices** tab (even with no
  speakers enrolled), so you can train entirely over the voice pipeline.
- Blocked entries in the recognition log get an **Add to speaker** button.
- **Create speaker (no samples)** to set up a profile and fill it later.
- The browser microphone is gracefully disabled in the add-on (HA ingress
  isn't a secure context, so `getUserMedia` is unavailable) with guidance
  toward upload / satellite training.

### Project
- MIT license, CI (pytest) and multi-arch GHCR publishing.

## 0.1.0 — Initial addon release

- Package Murdock as a Home Assistant add-on.
- Web UI served through HA ingress (no port forwarding needed).
- Supervisor token auto-injected so the HA integration works out of
  the box without the user minting a long-lived token.
- Persistent storage in `/data` — speakers, ONNX models, and recognition
  history survive addon updates and reinstalls.
- Multi-arch build for amd64 and aarch64.

Murdock features at first release:

- Wyoming-protocol proxy for faster-whisper / wyoming-whisper / Parakeet.
- CAM++ speaker embeddings + Silero VAD + liveness scoring.
- Sample quality scoring with configurable component weights.
- Auto-enroll with smart replacement of the lowest-quality sample.
- Per-satellite verify threshold overrides.
- Unknown-voice clustering and bulk-assign.
- Speaker backup / restore via ZIP.
- Recognition event log and stats.
- DE / EN UI.
