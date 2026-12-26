// SPDX-License-Identifier: MIT
package io.github.bobmcglobus.murdock;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetSocketAddress;
import java.net.MalformedURLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import me.jxl.kiosk.plugins.MicrophoneFrame;
import me.jxl.kiosk.plugins.PluginHost;

/** The plugin against a pretended app and a pretended Murdock. Run with -ea. */
public final class WakeWordPluginTest {
    private static final long MS = 1_000_000L;

    static final class Host implements PluginHost {
        final List<String> subscribed = Collections.synchronizedList(new ArrayList<>());
        final List<String> logs = Collections.synchronizedList(new ArrayList<>());
        volatile Map<String, Object> options;
        volatile MicrophoneListener listener;
        volatile int opened;
        volatile String message = "";
        volatile boolean error;

        @Override public void subscribe(String event) { subscribed.add(event); }
        @Override public void openMicrophone(Map<String, Object> options, MicrophoneListener listener) {
            this.options = options;
            this.listener = listener;
            opened++;
        }
        @Override public void status(String message, boolean error) { this.error = error; this.message = message; }
        @Override public void log(String message) { logs.add(message); }
        @Override public void showWindow(String title, String message, String button) {}
        @Override public void hideWindow() {}
    }

    /** Answers as wyoming_murdock/wake_senders.py does. */
    static final class Murdock implements AutoCloseable {
        final HttpServer server;
        final List<String> queries = Collections.synchronizedList(new ArrayList<>());
        final List<byte[]> sounds = Collections.synchronizedList(new ArrayList<>());
        volatile String key = "right-key";
        volatile int status;

        Murdock(int port) throws IOException {
            server = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 0);
            server.createContext("/wake-word", this::answer);
            server.start();
        }

        int port() { return server.getAddress().getPort(); }

        private void answer(HttpExchange exchange) throws IOException {
            ByteArrayOutputStream body = new ByteArrayOutputStream();
            try (InputStream in = exchange.getRequestBody()) {
                byte[] buffer = new byte[8192];
                int count;
                while ((count = in.read(buffer)) > 0) body.write(buffer, 0, count);
            }
            boolean known = ("Bearer " + key).equals(exchange.getRequestHeaders().getFirst("Authorization"));
            boolean post = exchange.getRequestMethod().equals("POST");
            int code = status != 0 ? status : !known ? 401 : post ? 202 : 200;
            if (code == 202) {
                sounds.add(body.toByteArray());
                queries.add(exchange.getRequestURI().getRawQuery());
            }
            byte[] text = (post ? "{\"ok\":true}" : "{\"satellite_id\":\"assist_satellite.kitchen\"}").getBytes("UTF-8");
            if (code == 302) exchange.getResponseHeaders().add("Location", "/elsewhere");
            exchange.sendResponseHeaders(code, text.length);
            exchange.getResponseBody().write(text);
            exchange.close();
        }

        @Override public void close() { server.stop(0); }
    }

    static Map<String, Object> settings(String address, String key) {
        Map<String, Object> settings = new HashMap<>();
        settings.put("address", address);
        settings.put("key", key);
        return settings;
    }

    static Map<String, Object> detected(String model, String phrase) {
        Map<String, Object> payload = new HashMap<>();
        payload.put("model", model);
        payload.put("phrase", phrase);
        return payload;
    }

    static void until(String what, Callable<Boolean> done) throws Exception {
        long end = System.nanoTime() + 10_000 * MS;
        while (!done.call()) {
            if (System.nanoTime() > end) throw new AssertionError("Never happened: " + what);
            Thread.sleep(10);
        }
    }

    /** 80 ms of sound whose samples are all {@code value}. */
    static byte[] sound(int value) {
        byte[] pcm = new byte[2560];
        for (int i = 0; i < pcm.length; i += 2) {
            pcm[i] = (byte) value;
            pcm[i + 1] = (byte) (value >> 8);
        }
        return pcm;
    }

    /** Fills the microphone from {@code fromMs} to {@code toMs} around {@code now}, each frame numbered from 1. */
    static void hear(Host host, long now, int fromMs, int toMs) {
        int number = 0;
        for (int at = fromMs; at < toMs; at += 80) host.listener.onFrame(new MicrophoneFrame(16000, 1, now + at * MS, sound(++number)));
    }

    static int sample(byte[] pcm, int index) {
        return (short) ((pcm[2 * index] & 0xff) | (pcm[2 * index + 1] << 8));
    }

    static void theBufferCutsToTheSample() {
        RecentSound recent = new RecentSound();
        long start = Long.MAX_VALUE - 3000 * MS;      // System.nanoTime() may start anywhere, and wrap
        for (int i = 0; i < 100; i++) recent.add(start + i * 80 * MS, sound(i));
        RecentSound.Cut cut = recent.around(start + 6000 * MS, 4000, 300);
        assert cut.beforeMs == 4000 : cut.beforeMs;
        assert cut.pcm.length == 4300 * 32 : cut.pcm.length;
        assert sample(cut.pcm, 0) == 25;              // 2000 ms in: frame 25 starts there
        assert sample(cut.pcm, 4000 * 16) == 75;
        // Asked for more than there is: what there is.
        cut = recent.around(start + 7900 * MS, 4000, 300);
        assert cut.beforeMs == 4000 && cut.pcm.length == 4100 * 32 : cut.pcm.length;
        // A moment within a frame.
        cut = recent.around(start + 1010 * MS, 100, 0);
        assert cut.beforeMs == 100 && sample(cut.pcm, 0) == 11 && sample(cut.pcm, 99 * 16) == 12;
    }

    static void theBufferForgets() {
        RecentSound recent = new RecentSound();
        for (int i = 0; i < 1000; i++) recent.add(i * 80 * MS, sound(i));
        // 80 s went in, no more than the last 15 stay.
        assert recent.around(1000 * 80 * MS, 80_000, 0).beforeMs <= 15_200;
        // One lost frame is no pause ...
        recent.add(1001 * 80 * MS, sound(7));
        assert recent.around(1002 * 80 * MS, 4000, 0).beforeMs == 3920;
        // ... but a muted minute is: what was said before it does not belong to what follows.
        recent.add(1800 * 80 * MS, sound(8));
        assert recent.around(1801 * 80 * MS, 4000, 0).beforeMs == 80;
        recent.clear();
        assert recent.around(1801 * 80 * MS, 4000, 300).pcm.length == 0;
    }

    static void addressesAreRead() throws Exception {
        String[][] good = {
            {"homeassistant.local", "http://homeassistant.local:10901/wake-word"},
            {" 192.0.2.7:20902 ", "http://192.0.2.7:20902/wake-word"},
            {"http://ha.example/", "http://ha.example:10901/wake-word"},
            {"https://ha.example/some/page?x=1", "https://ha.example/wake-word"},
            {"http://[2001:db8::7]", "http://[2001:db8::7]:10901/wake-word"},
        };
        for (String[] pair : good) assert MurdockClient.parse(pair[0]).toString().equals(pair[1]) : MurdockClient.parse(pair[0]);
        for (String bad : new String[] {"ftp://ha.example", "http://", "file:///etc/hosts", "ha:port"}) {
            try {
                throw new AssertionError(bad + " became " + MurdockClient.parse(bad));
            } catch (MalformedURLException expected) {
                // As it should.
            }
        }
        try {
            new MurdockClient("ha.example", "two\r\nlines");
            throw new AssertionError("A key must not add headers");
        } catch (MalformedURLException expected) {
            // As it should.
        }
    }

    static void aWakeWordIsSent() throws Exception {
        Host host = new Host();
        WakeWordPlugin plugin = new WakeWordPlugin();
        try (Murdock murdock = new Murdock(0)) {
            plugin.start(host, settings("127.0.0.1:" + murdock.port(), " right-key "));
            assert host.subscribed.equals(Collections.singletonList("wakeword.detected"));
            assert Boolean.TRUE.equals(host.options.get("passive")) : "It must never open the microphone by itself";
            until("connected", () -> host.message.equals("Connected to Murdock as assist_satellite.kitchen.") && !host.error);

            long now = System.nanoTime();
            hear(host, now, -5200, 800);
            plugin.onEvent("ks.wakeword.state", detected("x", "x"));
            plugin.onEvent("ks.wakeword.detected", detected("hey_juergen", "Hey J\u00fcrgen"));
            until("sent", () -> !murdock.sounds.isEmpty());
            assert murdock.queries.get(0).startsWith("phrase=Hey+J%C3%BCrgen&wake_ms=") : murdock.queries;
            int wakeMs = Integer.parseInt(murdock.queries.get(0).split("wake_ms=")[1]);
            byte[] sent = murdock.sounds.get(0);
            assert wakeMs >= 3999 && wakeMs <= 4000 : wakeMs;
            assert Math.abs(sent.length - 4300 * 32) <= 64 && sent.length >= wakeMs * 32 : sent.length;
            // The first 1200 ms, 15 frames, are older than what is sent.
            assert sample(sent, 0) >= 15 && sample(sent, 0) <= 17 : sample(sent, 0);
            until("told", () -> host.message.endsWith("Last sent: Hey J\u00fcrgen.") && !host.error);

            // Without a phrase, the model's name has to do.
            plugin.onEvent("ks.wakeword.detected", detected("satori", null));
            until("sent again", () -> murdock.sounds.size() == 2);
            assert murdock.queries.get(1).startsWith("phrase=satori&") : murdock.queries;
        } finally {
            plugin.stop();
        }
        for (String line : host.logs) assert !line.contains("right-key") : "The key must stay out of the log";
    }

    static void nothingIsSentWithoutSound() throws Exception {
        Host host = new Host();
        WakeWordPlugin plugin = new WakeWordPlugin();
        try (Murdock murdock = new Murdock(0)) {
            plugin.start(host, settings("http://127.0.0.1:" + murdock.port(), "right-key"));
            until("connected", () -> host.message.startsWith("Connected"));
            plugin.onEvent("ks.wakeword.detected", detected("satori", "Satori"));
            until("told", () -> host.message.startsWith("No sound") && host.error);
            assert murdock.sounds.isEmpty();
        } finally {
            plugin.stop();
        }
    }

    static void problemsAreNamedAndPass() throws Exception {
        Host host = new Host();
        WakeWordPlugin plugin = new WakeWordPlugin();
        plugin.start(host, settings("", ""));
        assert host.error && host.message.startsWith("Enter Murdock's address");
        plugin.configure(settings("ftp://ha.example", "k"));
        assert host.error && host.message.startsWith("This address or key cannot be right");
        Murdock first = new Murdock(0);
        int port = first.port();
        try (Murdock murdock = first) {
            plugin.configure(settings("127.0.0.1:" + port, "wrong-key"));
            until("unknown key", () -> host.error && host.message.startsWith("Murdock does not know this key"));
            // Another service on that port, one that sends the key elsewhere if it is let.
            murdock.status = 302;
            plugin.configure(settings("127.0.0.1:" + port, "right-key"));
            until("wrong port", () -> host.error && host.message.contains("not Murdock's port") && host.message.contains("302"));
        }
        plugin.configure(settings("127.0.0.1:" + port, "right-key"));
        until("no answer", () -> host.error && host.message.startsWith("No answer from 127.0.0.1:" + port));
        // Murdock comes back: nobody has to touch the tablet.
        try (Murdock murdock = new Murdock(port)) {
            until("connected by itself", () -> !host.error && host.message.startsWith("Connected"));
            // And a key that is taken back shows at the next wake word.
            murdock.key = "a-new-key";
            hear(host, System.nanoTime(), -4400, 800);
            plugin.onEvent("ks.wakeword.detected", detected("satori", "Satori"));
            until("refused", () -> host.error && host.message.startsWith("Murdock does not know this key"));
            assert murdock.sounds.isEmpty();
        } finally {
            plugin.stop();
        }
    }

    static void aFailedMicrophoneIsOpenedAgain() throws Exception {
        Host host = new Host();
        WakeWordPlugin plugin = new WakeWordPlugin();
        plugin.start(host, settings("", ""));
        host.listener.onClosed("microphone_failed");
        assert host.error && host.message.contains("microphone_failed");
        until("opened again", () -> host.opened == 2);
        plugin.stop();
    }

    static void stoppingIsQuick() throws Exception {
        Host host = new Host();
        WakeWordPlugin plugin = new WakeWordPlugin();
        // Takes the connection and never answers.
        try (java.net.ServerSocket silent = new java.net.ServerSocket(0, 5, java.net.InetAddress.getByName("127.0.0.1"))) {
            plugin.start(host, settings("127.0.0.1:" + silent.getLocalPort(), "right-key"));
            Thread.sleep(300);
            long before = System.nanoTime();
            plugin.stop();
            assert System.nanoTime() - before < 2500 * MS : "The app allows three seconds";
        }
        String last = host.message;
        host.listener.onFrame(new MicrophoneFrame(16000, 1, System.nanoTime(), sound(1)));
        plugin.onEvent("ks.wakeword.detected", detected("satori", "Satori"));
        Thread.sleep(700);
        assert host.message.equals(last);
    }

    public static void main(String[] args) throws Exception {
        boolean on = false;
        assert on = true;
        if (!on) throw new IllegalStateException("Run with -ea");
        WakeWordPlugin.retrySeconds = 1;
        theBufferCutsToTheSample();
        theBufferForgets();
        addressesAreRead();
        aWakeWordIsSent();
        nothingIsSentWithoutSound();
        problemsAreNamedAndPass();
        aFailedMicrophoneIsOpenedAgain();
        stoppingIsQuick();
        System.out.println("WakeWordPluginTest passed");
    }
}
