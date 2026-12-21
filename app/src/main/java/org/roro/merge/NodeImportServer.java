package org.roro.merge;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.security.MessageDigest;

/**
 * v1.6.2 node import: one-shot HTTP server bound to 127.0.0.1 only.
 * The roro-node app on the same phone POSTs unet-int8.ncnn.bin from its
 * inbox to http://127.0.0.1:18766/unet-int8.ncnn.bin with headers
 * Content-Length, X-Roro-Import: 1 and optionally X-Sha256: <hex>.
 * Streaming copy (1MB buffer), progress every 25MB, size + SHA-256
 * verification, atomic rename into app-private storage. Pure Java (no
 * Android imports) so it is unit-testable on the VM.
 */
public class NodeImportServer {
    public interface Log { void log(String line); }

    public static final int PORT = 18766;
    private final File dst;
    private final Log log;
    private volatile boolean stop = false;

    public NodeImportServer(File dst, Log log) {
        this.dst = dst;
        this.log = log;
    }

    public void stop() { stop = true; }

    /** Blocks until one successful import, deadline, or stop(). */
    public boolean serveOnce(long deadlineMs) {
        ServerSocket server = null;
        try {
            server = new ServerSocket(PORT, 1, InetAddress.getByName("127.0.0.1"));
            server.setSoTimeout(5000);
            log.log("خادم الاستيراد المحلي جاهز: http://127.0.0.1:" + PORT
                    + "/unet-int8.ncnn.bin (localhost فقط، بانتظار العقدة…)");
            long end = System.currentTimeMillis() + deadlineMs;
            while (!stop && System.currentTimeMillis() < end) {
                Socket s;
                try { s = server.accept(); }
                catch (java.net.SocketTimeoutException e) { continue; }
                try {
                    if (handle(s)) return true;
                } catch (Exception e) {
                    log.log("خطأ اتصال الاستيراد: " + e.getMessage());
                } finally {
                    try { s.close(); } catch (IOException ignored) { }
                }
            }
            log.log("انتهت مهلة خادم الاستيراد بدون نموذج كامل.");
            return false;
        } catch (Exception e) {
            log.log("تعذر فتح خادم الاستيراد المحلي: " + e);
            return false;
        } finally {
            if (server != null) try { server.close(); } catch (IOException ignored) { }
        }
    }

    private boolean handle(Socket s) throws Exception {
        s.setSoTimeout(120000);
        InputStream in = new BufferedInputStream(s.getInputStream(), 1 << 20);
        String head = readHead(in);
        if (head == null) return false;
        String[] lines = head.split("\r\n");
        String req = lines.length > 0 ? lines[0] : "";
        long length = -1;
        String sha = null;
        boolean marker = false;
        for (int i = 1; i < lines.length; i++) {
            int c = lines[i].indexOf(':');
            if (c < 0) continue;
            String k = lines[i].substring(0, c).trim().toLowerCase();
            String v = lines[i].substring(c + 1).trim();
            if (k.equals("content-length")) length = Long.parseLong(v);
            else if (k.equals("x-sha256")) sha = v.toLowerCase();
            else if (k.equals("x-roro-import")) marker = v.equals("1");
        }
        OutputStream out = s.getOutputStream();
        if (req.startsWith("GET /ping")) {
            reply(out, 200, "ok existing=" + (dst.exists() ? dst.length() : 0) + "\n");
            return false;
        }
        if (!(req.startsWith("POST /unet-int8.ncnn.bin")
                || req.startsWith("PUT /unet-int8.ncnn.bin"))) {
            reply(out, 404, "not found\n");
            return false;
        }
        if (!marker) { reply(out, 403, "missing X-Roro-Import\n"); return false; }
        if (length < 10L * 1048576) {
            reply(out, 400, "bad content-length\n");
            return false;
        }
        log.log("العقدة ترسل النموذج: " + (length / 1048576) + "MB…");
        File tmp = new File(dst.getParentFile(), dst.getName() + ".part");
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        FileOutputStream fos = new FileOutputStream(tmp);
        BufferedOutputStream bos = new BufferedOutputStream(fos, 1 << 20);
        byte[] buf = new byte[1 << 20];
        long total = 0, lastLog = 0;
        while (total < length) {
            int want = (int) Math.min(buf.length, length - total);
            int n = in.read(buf, 0, want);
            if (n < 0) break;
            bos.write(buf, 0, n);
            md.update(buf, 0, n);
            total += n;
            if (total - lastLog >= 25L * 1048576) {
                lastLog = total;
                log.log("  استُلم " + (total / 1048576) + "/"
                        + (length / 1048576) + "MB…");
            }
        }
        bos.close();
        if (total != length) {
            tmp.delete();
            reply(out, 400, "incomplete " + total + "/" + length + "\n");
            log.log("⛔ استلام ناقص " + total + "/" + length + " — حُذف الجزئي.");
            return false;
        }
        String got = hex(md.digest());
        if (sha != null && !sha.equals(got)) {
            tmp.delete();
            reply(out, 400, "sha256 mismatch\n");
            log.log("⛔ هاش النموذج لا يطابق — حُذف. المستلم: " + got);
            return false;
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) {
            reply(out, 500, "rename failed\n");
            return false;
        }
        reply(out, 200, "ok size=" + total + " sha256=" + got + "\n");
        log.log("✅ استُورد النموذج عبر العقدة: " + (total / 1048576)
                + "MB | sha256=" + got);
        return true;
    }

    private String readHead(InputStream in) throws IOException {
        StringBuilder sb = new StringBuilder();
        int matched = 0;
        int c;
        while ((c = in.read()) >= 0) {
            sb.append((char) c);
            if (sb.length() > 16384) return null;
            if ((matched == 0 || matched == 2) && c == '\r') matched++;
            else if ((matched == 1 || matched == 3) && c == '\n') {
                matched++;
                if (matched == 4) return sb.toString();
            } else matched = 0;
        }
        return null;
    }

    private void reply(OutputStream out, int code, String body) throws IOException {
        byte[] b = body.getBytes("UTF-8");
        String h = "HTTP/1.1 " + code + " X\r\nContent-Type: text/plain\r\n"
                + "Content-Length: " + b.length + "\r\nConnection: close\r\n\r\n";
        out.write(h.getBytes("UTF-8"));
        out.write(b);
        out.flush();
    }

    private static String hex(byte[] d) {
        StringBuilder sb = new StringBuilder();
        for (byte x : d) sb.append(String.format("%02x", x));
        return sb.toString();
    }
}
