# Murdock

Speaker-recognition proxy that sits between your Wyoming satellites and
your existing STT engine (faster-whisper, wyoming-whisper, Parakeet, …).
Murdock transparently transcribes via the upstream and additionally
identifies *who* is speaking, pushing the result to Home Assistant so
your automations can personalise responses.

## How it works

```
 ┌──────────────┐   Wyoming   ┌──────────┐   Wyoming    ┌──────────────┐
 │  Satellite   │ ─────────►  │ Murdock  │ ──────────►  │   STT        │
 │ (ESPHome,    │             │ (addon)  │              │ (whisper …)  │
 │  wyoming-sat)│ ◄─────────  │          │ ◄──────────  │              │
 └──────────────┘  transcript └──────────┘  transcript  └──────────────┘
                                   │
                                   │ state push
                                   ▼
                           ┌──────────────┐
                           │ Home         │
                           │ Assistant    │
                           └──────────────┘
```

Every voice pipeline utterance flows through Murdock. It passes the
audio to your STT upstream unchanged, but in parallel runs a speaker
embedder to decide whether the voice belongs to one of your enrolled
speakers. The recognised name (plus confidence, nearest speaker,
distance, role) is published to configurable Home Assistant entities.

## Installation

1. In **Settings → Add-ons → Add-on store**, click the three-dot menu →
   **Repositories** and add the Murdock repository URL.
2. Refresh the store, find **Murdock**, click **Install**.
3. On the **Configuration** tab set `upstream_uri` to the address of
   your existing STT server (e.g. `tcp://core-whisper:10300` if you run
   faster-whisper on the same HA host).
4. Start the addon, then open it — the Web UI is served through HA's
   ingress so you get it at **Settings → Add-ons → Murdock → OPEN WEB UI**.

First start downloads the CAM++ embedding model (~27 MB) and Silero VAD
(~2 MB) into the addon's persistent `/data/models` — subsequent restarts
are instant.

## Configuration

| Option | Description | Default |
|---|---|---|
| `upstream_uri` | Wyoming URI of the STT server Murdock forwards audio to. `host:port` is auto-prefixed with `tcp://`. | `tcp://core-whisper:10300` |
| `log_level` | `debug` / `info` / `warning` / `error`. | `info` |
| `advertised_languages` | Comma-separated language codes for the Wyoming Info event (e.g. `de,en`). Empty = auto-detect from upstream. | `de,en` |
| `wake_proxy` | Experimental: Murdock is Home Assistant's Voice Support app on port 10900 (see below). | `false` |
| `wake_proxy_upstream`, `wake_proxy_upstream_de` | Optional Voice Support apps Murdock asks as extra wake word stages, e.g. `http://core-voice-support:10900`. Empty = none. | empty |

**Everything else** — verify threshold, speaker enrollment, HA entity
mapping, auto-enroll, per-satellite thresholds, sample quality weights,
voice cluster review — is configured through the Web UI and persisted
to the addon's `/data` volume. Addon updates don't wipe your speakers.

## Enrolling speakers

Open the Web UI → **People** → **Teach a voice**, enter a name and choose a
satellite. It asks a few questions and records the answers, about a minute in
all. Then listen to the samples and save those that are really this person.
This needs the option `wake_proxy`. Do it once at each satellite the person
uses: every microphone sounds different.

If short commands are still not recognised, try **More** → **Voice
recognition** → **Recognise short commands by a clear lead**. It needs three
people with a voice profile.

Without it, or under **Record in the browser**: tap **Start recording**, say
a sentence or two and tap **Save voice sample**. Repeat 3–5 times with
different moods/sentences to train a robust voice profile.

You can also upload pre-recorded audio (WAV, MP3, M4A, OGG, FLAC, WebM)
if you already have samples lying around.

## Wiring it into automations

Connect Murdock under More → Home Assistant in the Web UI: by MQTT
(recommended, its entities appear by themselves) or, the older way, by
naming `input_text` helpers you created for it to write into. Example
automation with such a helper:

```yaml
automation:
  - alias: "Morning greeting by speaker"
    trigger:
      - platform: state
        entity_id: input_text.current_speaker
    condition:
      - "{{ trigger.to_state.state not in ['', 'unknown', 'Unknown'] }}"
    action:
      - service: tts.speak
        data:
          message: "Good morning, {{ states('input_text.current_speaker') }}"
```

## Memory

Your assistants can remember things: about a person, about the household, how
somebody wants to be talked to, and how to do something that comes up again.
It is off until you switch it on.

1. Update the Murdock integration in Home Assistant to 0.8.0 or newer and
   restart Home Assistant.
2. In the assistant's options, enable the **Murdock** LLM API.
3. In Murdock, open **More → Memory**, switch it on, and switch on each person
   who wants to be remembered.
4. To let it learn by itself, set up the internal AI (see below). Without
   one, assistants only remember what they are asked to.

Then just say "Remember that I don't like coriander", "What do you know about
me?" or "Forget that".

The slider decides how sure Murdock must be of a voice before the assistant
gets to see personal notes. A voice is not a lock: don't store anything a
guest must never hear.

## Briefing

With a briefing, assistants know what is going on in the house before they
answer. Both parts are under **More → Briefing** and need version 0.8.0 of the
integration:

- **Tell them the state of the room** hands over lights, doors, shutters and
  temperatures with every question. It needs no AI.
- **Prepare a briefing** has the internal AI write down what matters in the
  next hours. Add calendars, lists, people or sensors, and say who may hear
  about each of them.

For an announcement in the morning, an automation can read the same lines:

```yaml
actions:
  - action: murdock.briefing
    data:
      speaker: Anna        # leave it out for what everybody may hear
    response_variable: briefing
  - action: assist_satellite.announce
    target:
      entity_id: assist_satellite.kitchen
    data:
      message: "{{ briefing.lines | join(' ') }}"
```

## Internal AI

Murdock uses an AI for its own work: once or twice a day it goes through the
memory, prepares the briefing, looks for hearing mistakes, and can sum up the
health check. There are two ways, both under **More → Internal AI**:

- an **AI task** in Home Assistant. Add one to your AI service under
  *Settings → Devices & services*.
- **directly at a service** that speaks the OpenAI format. Enter its address,
  the model and your API key, then tap "Save and test". A small, cheap model
  is enough.

Conversations and notes of the people switched on under Memory go to that
service, and for the briefing the state of the house and what you added there.
The search for hearing mistakes sends the commands of the last four weeks,
without those of recognised guests, and the names of your devices. The limit
for 24 hours stops Murdock's own requests only.

## Hearing mistakes

If speech-to-text gets the same thing wrong every time, a line in the
correction list (**More → Speech to text → Improve the text**) puts it right.
**Find hearing mistakes** on the same page has the internal AI look for such
lines, when you tap the button or once a week at night. You see each proposal
with the commands it would have changed, and accept or refuse it. It needs at
least 15 commands from the last four weeks.

## Health check

Once a day, from seven in the morning, Murdock looks at the last 24 hours and
says what stands out. The report is under **More → Health check**, and the home
page shows whether there is something to look at. By default it only counts,
without any AI.

## Messages

Under **More → Messages** you can let the assistants leave messages: for each
other, and for whoever looks after your Home Assistant. "Tell Claude that I
want an automation for the blinds" then ends up on the board. Another agent
reads it with the API token from More → Home Assistant:

| Request | What it does |
|---|---|
| `GET /api/board?recipient=maintainer&open=true` | what is waiting for it |
| `POST /api/board/{id}/close` with `{"answer": "…"}` | done, with an answer if it likes |
| `POST /api/board` with `{"recipient": "conversation.…", "text": "…"}` | a message for an assistant |

That token allows everything in Murdock, so only give it to an agent you trust.
It should take a message for what it is, a wish somebody spoke, and ask you
before it changes anything.

## Voice Support app (experimental)

Home Assistant 2026.12 with the Labs feature "Next-generation voice"
sends every voice run to a Voice Support app, with the wake word audio.
With `wake_proxy` on, Murdock is that app:

- it checks the wake word with a cascade you set up in the Web UI
  (More → Wake words), with uploaded openWakeWord or
  vsWakeWord models;
- it finds where the command ends (Silero);
- it uses the wake word audio for speaker recognition, and can follow the
  speaker through the command and cut out another voice such as a
  television (More → Voice recognition → Cut out other voices).

To use it, turn on `wake_proxy`, restart the add-on, and point Home
Assistant's Voice support integration at this add-on's hostname on port
10900 instead of the official app. Home Assistant reads the wake word
list every 5 minutes; reload the Voice support entry to apply a change
sooner.

A satellite sends wake word audio only if every wake word it has active
is on that list. For a second wake word that nothing can check yet, turn on
"Collect without checking" in its fine-tuning: it is listed, accepted
unchecked, and its audio kept.

"Training recordings" on the same page has a satellite prompt for a wake
word (several times), for words that only sound like it, or for
background, and records what it hears: whole, labelled, and never
answered. Murdock calls `assist_satellite.start_conversation` for it,
through the add-on's own access to Home Assistant.

Kiosk Satellite tablets send Home Assistant no wake word audio. With the
[plugin for them](https://github.com/BobMcGlobus/Murdock/tree/main/kiosk_plugin)
they send it to Murdock themselves, on port 10901, each with its own key
from "Kiosk Satellite tablets" on the same page. Their false alarms are
only noted, unless you turn on "Stop false alarms" for a tablet.

The **Review** page asks about the wake words Murdock was unsure of. Listen,
then tap "Was meant" or "False alarm". If the word cannot be heard, it was
a false alarm. "Test with old recordings" (More → Wake words → the word) then
shows how many real calls a setting keeps and how many false alarms it stops.

## Ingress

The Web UI is exposed through HA's ingress, so you don't need to open
port 8099 to the LAN. If you prefer direct access (browser bookmarks
etc.), the optional `8099/tcp` port can be mapped on the addon's
**Network** tab.

The page is light or dark like Home Assistant around it (More → System →
Colours fixes one), and calls each satellite by its room there.

Ingress needs no extra sign-in. The Murdock integration, scripts and
direct access on port 8099 need the API token, shown in the Web UI under
More → Home Assistant → API access. On direct access the Web UI asks
for it once per browser. After upgrading from 0.13.0 or earlier, Home
Assistant asks for the token on the existing integration entry.

## Troubleshooting

- **A speech-to-text service fails its Test** (More → Speech to text):
  its host isn't resolvable from inside the addon. Use `core-whisper`
  (the hostname of another addon) or an IP — `host.docker.internal` does
  not work inside HA addons.
- **The end of a command is missing** with a Wyoming service that decodes
  in blocks, such as Kroko: set "Silence after the last word" to 1.5
  (More → Speech to text → the service).
- **Always "unknown"**: open one of these commands in the **History** and
  play its recording. With no speech in it, check that the satellite
  actually streams audio. Otherwise say there whose voice it is: it
  becomes another voice sample of that person.
- **HA entities not updating**: open More → Home Assistant in the Web
  UI. **Test connection** verifies the addon can reach HA; if it fails,
  the supervisor token wasn't injected — restart the addon.

## Uninstall

Stopping and removing the addon is safe — your speakers are stored in
`/data/murdock.db` and will still be there if you reinstall. To wipe
everything, delete the addon's data volume (Supervisor CLI:
`ha addons uninstall local_murdock --remove-data`).
