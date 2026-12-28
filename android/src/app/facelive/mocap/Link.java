// SPDX-License-Identifier: GPL-3.0-or-later
package app.facelive.mocap;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.InterfaceAddress;
import java.net.NetworkInterface;
import java.net.SocketTimeoutException;
import java.net.URL;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Talks to Blender. Plain Java, so it also runs on a computer for tests. */
final class Link {
    static final int PORT = 8766;
    private static final byte[] QUESTION = "FACE_LIVE?".getBytes();

    private Link() { }

    /** POST. Returns {status, answer}; status 0 means that Blender could not be reached. */
    static String[] post(String address, String path, String body) {
        try {
            HttpURLConnection link = (HttpURLConnection) new URL("http://" + address + "/" + path).openConnection();
            link.setConnectTimeout(2000);
            link.setReadTimeout(20000);
            link.setDoOutput(true);
            byte[] data = body.getBytes("UTF-8");
            link.setFixedLengthStreamingMode(data.length);
            link.getOutputStream().write(data);
            int status = link.getResponseCode();
            // Reading to the end keeps the connection open for the next frame.
            InputStream in = status < 400 ? link.getInputStream() : link.getErrorStream();
            ByteArrayOutputStream answer = new ByteArrayOutputStream();
            byte[] part = new byte[4096];
            for (int n; in != null && (n = in.read(part)) > 0; ) answer.write(part, 0, n);
            if (in != null) in.close();
            return new String[] {String.valueOf(status), answer.toString("UTF-8")};
        } catch (IOException | IllegalArgumentException error) {
            return new String[] {"0", String.valueOf(error.getMessage())};
        }
    }

    static void download(String url, File to) throws IOException {
        HttpURLConnection link = (HttpURLConnection) new URL(url).openConnection();
        link.setConnectTimeout(5000);
        link.setReadTimeout(20000);
        if (link.getResponseCode() != 200) throw new IOException("error " + link.getResponseCode());
        try (InputStream in = link.getInputStream()) {
            Files.copy(in, to.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /** Asks the whole network for Blender. Returns "address|answer" for each one found. */
    static List<String> find(int millis) {
        List<String> found = new ArrayList<>();
        try (DatagramSocket socket = new DatagramSocket()) {
            socket.setBroadcast(true);
            List<InetAddress> targets = new ArrayList<>();
            targets.add(InetAddress.getByName("255.255.255.255"));
            for (NetworkInterface card : Collections.list(NetworkInterface.getNetworkInterfaces()))
                if (card.isUp()) for (InterfaceAddress own : card.getInterfaceAddresses())
                    if (own.getBroadcast() != null) targets.add(own.getBroadcast());
            for (InetAddress target : targets) {
                try {
                    socket.send(new DatagramPacket(QUESTION, QUESTION.length, target, PORT));
                } catch (IOException ignored) {
                    // this card has no route, the others may
                }
            }
            long end = System.currentTimeMillis() + millis;
            byte[] space = new byte[512];
            for (long left; (left = end - System.currentTimeMillis()) > 0; ) {
                socket.setSoTimeout((int) left);
                DatagramPacket packet = new DatagramPacket(space, space.length);
                socket.receive(packet);
                String line = packet.getAddress().getHostAddress() + "|" + new String(packet.getData(), 0, packet.getLength(), "UTF-8");
                if (!found.contains(line)) found.add(line);
            }
        } catch (SocketTimeoutException done) {
            // everyone who wanted to answer has
        } catch (IOException ignored) {
            // no network
        }
        return found;
    }
}
