// SPDX-License-Identifier: MIT
package io.github.bobmcglobus.murdock;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.MalformedURLException;
import java.net.URL;
import java.net.URLEncoder;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Talks to the one address Murdock takes wake words at (wyoming_murdock/wake_senders.py). */
final class MurdockClient {
    static final int PORT = 10901;
    private static final int TIMEOUT_MS = 5000;
    private static final int MAX_ANSWER = 4096;
    private static final Pattern SATELLITE = Pattern.compile("\"satellite_id\"\\s*:\\s*\"([^\"]{1,200})\"");

    /** Murdock, or whatever else is at the address, said no. */
    static final class Refused extends IOException {
        final int status;

        Refused(int status) {
            super("HTTP " + status);
            this.status = status;
        }
    }

    private final URL url;
    private final String key;
    private volatile HttpURLConnection open;

    MurdockClient(String address, String key) throws MalformedURLException {
        this.url = parse(address);
        this.key = key.trim();
        // It goes into a header, where only these belong. Murdock's keys have no others.
        if (!this.key.matches("[\\x21-\\x7e]+")) throw new MalformedURLException("not a key");
    }

    /** "homeassistant.local", with or without http:// and a port. */
    static URL parse(String address) throws MalformedURLException {
        String text = address.trim();
        URL given = new URL(text.contains("://") ? text : "http://" + text);
        String protocol = given.getProtocol();
        if (!protocol.equals("http") && !protocol.equals("https")) throw new MalformedURLException("not a web address");
        if (given.getHost().isEmpty()) throw new MalformedURLException("no host");
        int port = given.getPort() < 0 && protocol.equals("http") ? PORT : given.getPort();
        return new URL(protocol, given.getHost(), port, "/wake-word");
    }

    String host() {
        return url.getPort() < 0 ? url.getHost() : url.getHost() + ":" + url.getPort();
    }

    /** Which satellite Murdock knows this key as. */
    String whoAmI() throws IOException {
        String answer = request("GET", "", null);
        Matcher found = SATELLITE.matcher(answer);
        // Something else that answers every request.
        if (!found.find()) throw new Refused(200);
        return found.group(1);
    }

    void send(String phrase, int wakeMs, byte[] pcm) throws IOException {
        request("POST", "?phrase=" + URLEncoder.encode(phrase, "UTF-8") + "&wake_ms=" + wakeMs, pcm);
    }

    /** Ends a request that is under way, from another thread. */
    void close() {
        HttpURLConnection connection = open;
        if (connection != null) connection.disconnect();
    }

    private String request(String method, String query, byte[] body) throws IOException {
        HttpURLConnection connection = (HttpURLConnection) new URL(url, "/wake-word" + query).openConnection();
        open = connection;
        try {
            connection.setConnectTimeout(TIMEOUT_MS);
            connection.setReadTimeout(TIMEOUT_MS);
            // The key is for this address only.
            connection.setInstanceFollowRedirects(false);
            connection.setUseCaches(false);
            connection.setRequestMethod(method);
            connection.setRequestProperty("Authorization", "Bearer " + key);
            connection.setRequestProperty("Connection", "close");
            if (body != null) {
                connection.setDoOutput(true);
                connection.setRequestProperty("Content-Type", "application/octet-stream");
                connection.setFixedLengthStreamingMode(body.length);
                try (OutputStream out = connection.getOutputStream()) {
                    out.write(body);
                }
            }
            int status = connection.getResponseCode();
            if (status < 200 || status > 299) throw new Refused(status);
            try (InputStream in = connection.getInputStream()) {
                return read(in);
            }
        } finally {
            open = null;
            connection.disconnect();
        }
    }

    private static String read(InputStream in) throws IOException {
        ByteArrayOutputStream answer = new ByteArrayOutputStream();
        byte[] buffer = new byte[1024];
        int count;
        while (answer.size() < MAX_ANSWER && (count = in.read(buffer)) > 0) answer.write(buffer, 0, count);
        return answer.toString("UTF-8");
    }
}
