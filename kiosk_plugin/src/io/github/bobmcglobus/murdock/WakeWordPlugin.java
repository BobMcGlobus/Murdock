// SPDX-License-Identifier: MIT
package io.github.bobmcglobus.murdock;

import java.io.IOException;
import java.net.MalformedURLException;
import java.util.Collections;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import me.jxl.kiosk.plugins.KioskPlugin;
import me.jxl.kiosk.plugins.MicrophoneFrame;
import me.jxl.kiosk.plugins.PluginHost;

/**
 * Hands Murdock the sound of each wake word this device went off at.
 *
 * It listens along while wake word detection has the microphone open and keeps
 * the last seconds in memory. Only when the app reports a wake word are the
 * seconds around it sent, to the one address in the settings.
 */
public final class WakeWordPlugin implements KioskPlugin {
    /**
     * The app reports a wake word after it has agreed with the other devices in
     * the room and switched the screen on, so it lies back by up to a few
     * seconds. Murdock looks for it in what it gets.
     */
    static final int BEFORE_MS = 4000;
    static final int AFTER_MS = 300;
    /** Sound reaches the plugin in pieces of 80 ms and after echo cancellation. */
    private static final int LATE_MS = 250;
    /** Less cannot be a wake word, and Murdock does not take it. */
    private static final int MIN_WAKE_MS = 300;
    private static final int MAX_PHRASE = 60;
    static int retrySeconds = 60;

    private final RecentSound recent = new RecentSound();
    private PluginHost host;
    private ScheduledExecutorService worker;
    private volatile boolean alive;
    private volatile MurdockClient murdock;
    // Used by the worker only.
    private Future<?> recheck;
    private String knownAs;

    @Override public void start(PluginHost host, Map<String, Object> settings) {
        this.host = host;
        alive = true;
        worker = Executors.newSingleThreadScheduledExecutor(task -> {
            Thread thread = new Thread(task, "murdock-wake-words");
            thread.setDaemon(true);
            return thread;
        });
        host.subscribe("wakeword.detected");
        listen();
        configure(settings);
    }

    @Override public void configure(Map<String, Object> settings) {
        MurdockClient before = murdock;
        murdock = null;
        if (before != null) before.close();
        String address = text(settings.get("address"));
        String key = text(settings.get("key"));
        if (address.isEmpty() || key.isEmpty()) {
            status("Enter Murdock's address and the key of this device.", true);
            return;
        }
        try {
            murdock = new MurdockClient(address, key);
        } catch (MalformedURLException error) {
            status("This address or key cannot be right. The address looks like homeassistant.local:" + MurdockClient.PORT + ".", true);
            return;
        }
        later(this::check, 0);
    }

    @Override public void onEvent(String event, Map<String, Object> payload) {
        if (!event.equals("ks.wakeword.detected")) return;
        long reported = System.nanoTime();
        String phrase = text(payload.get("phrase"));
        String word = phrase.isEmpty() ? text(payload.get("model")) : phrase;
        if (word.isEmpty()) return;
        later(() -> send(word.length() > MAX_PHRASE ? word.substring(0, MAX_PHRASE) : word, reported), AFTER_MS + LATE_MS);
    }

    @Override public void execute(String command, Map<String, Object> arguments) {
        throw new IllegalArgumentException("This plugin has no actions");
    }

    @Override public void stop() throws InterruptedException {
        alive = false;
        MurdockClient client = murdock;
        murdock = null;
        worker.shutdownNow();
        if (client != null) client.close();
        worker.awaitTermination(2, TimeUnit.SECONDS);
        recent.clear();
    }

    /** Only while something else has the microphone open: this never opens it by itself. */
    private void listen() {
        host.openMicrophone(Collections.singletonMap("passive", true), new PluginHost.MicrophoneListener() {
            @Override public void onFrame(MicrophoneFrame frame) {
                if (alive && frame.sampleRate() == 16000 && frame.channels() == 1) recent.add(frame.timestampNanos(), frame.data());
            }

            @Override public void onClosed(String reason) {
                recent.clear();
                if (!alive) return;
                status("The microphone is not available (" + reason + ").", true);
                if (reason.equals("microphone_failed")) later(WakeWordPlugin.this::listen, retrySeconds * 1000L);
            }
        });
    }

    private void send(String word, long reported) {
        MurdockClient client = murdock;
        if (client == null) return;
        RecentSound.Cut cut = recent.around(reported, BEFORE_MS, AFTER_MS);
        if (cut.beforeMs < MIN_WAKE_MS) {
            status("No sound from the microphone at the last wake word, so nothing was sent.", true);
            return;
        }
        try {
            client.send(word, cut.beforeMs, cut.pcm);
        } catch (IOException error) {
            if (client != murdock) return;
            log("Not sent: " + error);
            // Says what is wrong, and goes on asking until it works.
            check();
            return;
        }
        if (client != murdock) return;
        if (knownAs == null) check();
        if (knownAs != null) status(connected() + " Last sent: " + word + ".", false);
    }

    private void check() {
        MurdockClient client = murdock;
        if (client == null) return;
        if (recheck != null) recheck.cancel(false);
        recheck = null;
        knownAs = null;
        String problem;
        try {
            String name = client.whoAmI();
            if (client != murdock) return;
            knownAs = name;
            status(connected(), false);
            return;
        } catch (MurdockClient.Refused refused) {
            problem = refused.status == 401
                ? "Murdock does not know this key. Create a new one in Murdock under More > Wake words."
                : client.host() + " answers, but it is not Murdock's port for wake words (" + refused.getMessage() + "). Usually that is " + MurdockClient.PORT + ".";
        } catch (IOException error) {
            log("No answer: " + error);
            problem = "No answer from " + client.host() + ". Is the port opened in the configuration of the Murdock add-on?";
        }
        if (client != murdock) return;
        status(problem, true);
        recheck = later(this::check, retrySeconds * 1000L);
    }

    private String connected() {
        return "Connected to Murdock as " + knownAs + ".";
    }

    /** Runs on the plugin's own thread: the app allows its callbacks three seconds. */
    private Future<?> later(Runnable task, long delayMs) {
        try {
            return worker.schedule(() -> {
                try {
                    if (alive) task.run();
                } catch (RuntimeException error) {
                    log("Failed: " + error);
                }
            }, delayMs, TimeUnit.MILLISECONDS);
        } catch (RejectedExecutionException stopped) {
            return null;
        }
    }

    private void status(String message, boolean error) {
        try {
            if (alive) host.status(message, error);
        } catch (RuntimeException revoked) {
            // Stopped in the meantime.
        }
    }

    private void log(String message) {
        try {
            if (alive) host.log(message);
        } catch (RuntimeException revoked) {
            // Stopped in the meantime.
        }
    }

    private static String text(Object value) {
        return value == null ? "" : value.toString().trim();
    }
}
