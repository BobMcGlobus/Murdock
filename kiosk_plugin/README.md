# Murdock wake words: a plugin for Kiosk Satellite

[Kiosk Satellite](https://github.com/jxlarrea/kiosk-satellite) does not hand
the sound of its wake words to Home Assistant, so Murdock can neither check
them nor keep them to train a better model with. This plugin sends that sound
to Murdock itself. It is experimental.

**What it sends:** when the tablet goes off at a wake word, the 4 seconds
before the report and 0.3 seconds after it, with the wake word's name. Murdock
looks for the wake word in there and keeps 2 seconds before it. The plugin
holds the last 15 seconds in memory, never writes sound to the tablet and
sends nothing at any other time. It listens along only while wake word
detection has the microphone open. A muted tablet sends nothing.

**What Murdock does with it:** it runs the checks set up for that wake word,
shows the recording on the Review page and, once judged, keeps it as training
data. If "Stop false alarms" is on for the tablet, the command of a refused
wake word is dropped. The tablet has played its chime by then.

## Set up

You need Kiosk Satellite 2026.12.28 or later and Murdock as Home Assistant's
Voice Support app (`wake_proxy`).

1. In the Murdock add-on's configuration, under Network, enter 10901 for the
   port "Wake words from Kiosk Satellite tablets" and restart the add-on.
2. In Murdock, open More → Wake words → Kiosk Satellite tablets and create a
   key for the tablet.
3. On the tablet or in its Remote Admin, open Plugin Manager → Developer
   Tools → Install from ZIP and choose `murdock-wake-words-<version>.zip`.
4. In the plugin's settings, enter the address of Home Assistant with port
   10901 and the key, then enable the plugin. It says "Connected to Murdock
   as …" when both are right.

The key only allows handing over wake words for this one tablet. The port
speaks plain HTTP: use it in your own network, and do not open it to the
internet.

## Build

`.github/workflows/kiosk-plugin.yml` tests and builds the ZIP with the
[Kiosk Satellite plugin SDK](https://github.com/jxlarrea/kiosk-satellite-plugins)
(Apache-2.0, needed for building only). To do it on your own computer, with a
JDK and the Android SDK (platform 35, build tools 35):

```sh
git clone https://github.com/jxlarrea/kiosk-satellite-plugins sdk
python3 sdk/tools/build.py kiosk_plugin --android-platform 35
```
