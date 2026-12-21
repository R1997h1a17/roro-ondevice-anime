package org.roro.merge.runtime;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** Pure-Java protocol core: manifest, guards, provider report, resident
 *  cache delta, shader-source validation. Host-unit-tested; the Android
 *  layer (org.roro.merge.runtime) adds GLES + MediaCodec only. */
public final class Core {
    private Core() {}

    // ------------------------------------------------------------ manifest
    public static final class JobManifest {
        public String jobId, jobType, provider, fromAsset, toAsset;
        public int width = 720, height = 1280, fps = 30, frames = 0;
        public double durationS = 1.0;
        public Map<String, Object> params = new LinkedHashMap<>();
        public Map<String, Object> guards = new LinkedHashMap<>();
        public List<Map<String, Object>> files = new ArrayList<>();
        public Map<String, Object> raw = new LinkedHashMap<>();

        public static JobManifest parse(String json) {
            JobManifest j = new JobManifest();
            j.raw = MiniJson.parseObject(json);
            j.jobId = MiniJson.str(j.raw, "job_id", "");
            j.jobType = MiniJson.str(j.raw, "job_type", "");
            j.provider = MiniJson.str(j.raw, "provider", "");
            j.fromAsset = MiniJson.str(j.raw, "from_asset", "");
            j.toAsset = MiniJson.str(j.raw, "to_asset", "");
            j.width = (int) MiniJson.num(j.raw, "width", 720);
            j.height = (int) MiniJson.num(j.raw, "height", 1280);
            j.fps = (int) MiniJson.num(j.raw, "fps", 30);
            j.durationS = MiniJson.num(j.raw, "duration_s", 1.0);
            j.frames = (int) MiniJson.num(j.raw, "frames",
                    Math.round(j.fps * j.durationS));
            j.params = MiniJson.obj(j.raw, "params");
            j.guards = MiniJson.obj(j.raw, "guards");
            for (Object o : MiniJson.arr(j.raw, "files")) {
                if (o instanceof Map) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> f = (Map<String, Object>) o;
                    j.files.add(f);
                }
            }
            List<String> problems = j.validate();
            if (!problems.isEmpty())
                throw new IllegalArgumentException("bad manifest: " + problems);
            return j;
        }

        public List<String> validate() {
            List<String> p = new ArrayList<>();
            if (jobId.isEmpty()) p.add("job_id missing");
            if (!jobType.equals("shader-fx") && !jobType.equals("scene-render")
                    && !jobType.equals("mediacodec")
                    && !jobType.equals("onnx-gpu-batch")
                    && !jobType.equals("storage-cache"))
                p.add("unsupported job_type " + jobType);
            if (width <= 0 || width > 3840 || (width % 2) != 0)
                p.add("width must be even, 2..3840");
            if (height <= 0 || height > 3840 || (height % 2) != 0)
                p.add("height must be even, 2..3840");
            if (fps < 1 || fps > 120) p.add("fps out of range");
            if (frames < 1 || frames > fps * 60) p.add("frames out of range (max 60s chunk)");
            for (Map<String, Object> f : files) {
                String name = MiniJson.str(f, "name", "");
                // Bundle files are flat names only: no path traversal.
                if (name.isEmpty() || name.contains("/") || name.contains("\\")
                        || name.contains(".."))
                    p.add("unsafe file name " + name);
                if (MiniJson.str(f, "sha256", "").length() != 64)
                    p.add("file " + name + " sha256 missing/short");
            }
            return p;
        }

        /** Fragment shader passes in execution order. Uses the
         *  manifest pass_order when present (v95 packager); falls back
         *  to transition-first alphabetical for older bundles. */
        public List<String> shaderFiles() {
            List<Object> order = MiniJson.arr(raw, "pass_order");
            if (!order.isEmpty()) {
                List<String> out = new ArrayList<>();
                for (Object o : order)
                    if (o instanceof String) out.add((String) o);
                return out;
            }
            List<String> out = new ArrayList<>();
            for (Map<String, Object> f : files) {
                String n = MiniJson.str(f, "name", "");
                if (n.endsWith(".frag")) out.add(n);
            }
            out.sort((a, b) -> {
                boolean at = a.equals("transition.frag");
                boolean bt = b.equals("transition.frag");
                if (at != bt) return at ? -1 : 1;
                return a.compareTo(b);
            });
            return out;
        }
    }

    // -------------------------------------------------------------- guards
    public static final class Guards {
        public double batteryTempCMax = 42.0;
        public int batteryLevelMinPct = 30;
        public boolean requireChargerForBatch = true;
        public int maxContinuousGpuMin = 10;

        public static Guards from(Map<String, Object> m) {
            Guards g = new Guards();
            if (m == null) return g;
            g.batteryTempCMax = MiniJson.num(m, "battery_temp_c_max", g.batteryTempCMax);
            g.batteryLevelMinPct = (int) MiniJson.num(m, "battery_level_min_pct", g.batteryLevelMinPct);
            g.requireChargerForBatch = MiniJson.bool(m, "require_charger_for_batch", g.requireChargerForBatch);
            g.maxContinuousGpuMin = (int) MiniJson.num(m, "max_continuous_gpu_min", g.maxContinuousGpuMin);
            return g;
        }

        /** @return "ok" or a pause reason. Batch jobs only; a single
         *  short job may run unplugged if level is healthy. */
        public String check(double tempC, int levelPct, boolean charging,
                            long gpuBusyMs, boolean batch) {
            if (tempC > batteryTempCMax) return "pause: battery temp " + tempC + "C";
            if (batch && requireChargerForBatch && !charging)
                return "pause: not on charger";
            if (levelPct < batteryLevelMinPct) return "pause: battery low " + levelPct + "%";
            if (gpuBusyMs > maxContinuousGpuMin * 60_000L) return "pause: cooldown";
            return "ok";
        }
    }

    // ------------------------------------------------------ provider report
    /** Silent CPU fallback is a failed job (v92/v93 contract). */
    public static Map<String, Object> validateReport(String requested,
            String used, double tempC, List<Map<String, Object>> outputs) {
        List<String> problems = new ArrayList<>();
        if ("cpu".equals(used) && requested != null && !"cpu".equals(requested))
            problems.add("silent CPU fallback: requested " + requested + ", got cpu");
        if (tempC > 42.0) problems.add("battery temp over guard: " + tempC);
        if (outputs == null || outputs.isEmpty()) problems.add("no outputs");
        else for (Map<String, Object> o : outputs)
            if (MiniJson.str(o, "sha256", "").length() != 64)
                problems.add("output " + o.get("name") + " missing sha256");
        Map<String, Object> r = new LinkedHashMap<>();
        r.put("ok", problems.isEmpty());
        r.put("problems", problems);
        r.put("provider_requested", requested);
        r.put("provider_used", used);
        return r;
    }

    // ------------------------------------------------------- resident cache
    public static String sha256(File f) throws IOException {
        MessageDigest md;
        try { md = MessageDigest.getInstance("SHA-256"); }
        catch (Exception e) { throw new IOException(e); }
        try (InputStream in = new FileInputStream(f)) {
            byte[] buf = new byte[64 * 1024];
            int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        StringBuilder b = new StringBuilder();
        for (byte x : md.digest()) b.append(String.format("%02x", x));
        return b.toString();
    }

    /** Resident asset cache: assets live on POCO once, jobs reference
     *  them by id ("resident:<id>"); sync is sha256-delta only. */
    public static final class ResidentCache {
        public final File root; // <root>/assets/<id>

        public ResidentCache(File root) { this.root = root; }

        public File assetFile(String id) {
            String clean = id.startsWith("resident:") ? id.substring(9) : id;
            if (clean.contains("/") || clean.contains("\\") || clean.contains(".."))
                throw new IllegalArgumentException("unsafe asset id " + id);
            return new File(new File(root, "assets"), clean);
        }

        /** Resolve an asset id to an existing file, trying image exts. */
        public File resolve(String id) {
            File direct = assetFile(id);
            if (direct.isFile()) return direct;
            for (String ext : new String[]{".png", ".jpg", ".jpeg", ".webp", ".mp4"}) {
                File f = new File(direct.getPath() + ext);
                if (f.isFile()) return f;
            }
            return null;
        }

        /** Index of resident assets: id -> sha256 (computed, cached by
         *  size+mtime sidecar is a later optimisation; correctness first). */
        public Map<String, String> index() throws IOException {
            Map<String, String> idx = new TreeMap<>();
            File dir = new File(root, "assets");
            File[] fs = dir.listFiles();
            if (fs == null) return idx;
            for (File f : fs) if (f.isFile()) idx.put(f.getName(), sha256(f));
            return idx;
        }

        /** Delta plan vs desired id->sha256: what to upload / delete. */
        public Map<String, Object> planDelta(Map<String, String> desired)
                throws IOException {
            Map<String, String> have = index();
            List<String> upload = new ArrayList<>(), keep = new ArrayList<>(),
                    stale = new ArrayList<>();
            for (Map.Entry<String, String> e : desired.entrySet()) {
                if (e.getValue().equals(have.get(e.getKey()))) keep.add(e.getKey());
                else upload.add(e.getKey());
            }
            for (String id : have.keySet())
                if (!desired.containsKey(id)) stale.add(id);
            Map<String, Object> plan = new LinkedHashMap<>();
            plan.put("upload", upload);
            plan.put("keep", keep);
            plan.put("stale", stale);
            return plan;
        }

        /** Verify every manifest file in a bundle dir by sha256. */
        public static List<String> verifyBundle(File bundleDir, JobManifest j)
                throws IOException {
            List<String> problems = new ArrayList<>();
            for (Map<String, Object> f : j.files) {
                String name = MiniJson.str(f, "name", "");
                File file = new File(bundleDir, name);
                if (!file.isFile()) { problems.add("missing " + name); continue; }
                long wantBytes = (long) MiniJson.num(f, "bytes", -1);
                if (wantBytes >= 0 && file.length() != wantBytes)
                    problems.add(name + " size " + file.length() + " != " + wantBytes);
                if (!sha256(file).equals(MiniJson.str(f, "sha256", "")))
                    problems.add(name + " sha256 mismatch");
            }
            return problems;
        }
    }

    // --------------------------------------------------- shader validation
    /** Host-side sanity for a wrapped GLSL ES 3.0 fragment shader.
     *  Real compile happens on Adreno; this catches truncated bundles. */
    public static List<String> validateShader(String src) {
        List<String> p = new ArrayList<>();
        if (!src.contains("#version 300 es")) p.add("missing #version 300 es");
        if (!src.contains("void main")) p.add("missing main()");
        if (!src.contains("out vec4")) p.add("missing out vec4");
        int open = 0;
        for (int i = 0; i < src.length(); i++) {
            char c = src.charAt(i);
            if (c == '{') open++;
            if (c == '}') open--;
            if (open < 0) { p.add("unbalanced braces"); break; }
        }
        if (open != 0) p.add("unbalanced braces: depth " + open);
        if (src.length() > 256 * 1024) p.add("shader suspiciously large");
        return p;
    }

    public static String readUtf8(File f) throws IOException {
        return new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
    }

    public static void writeUtf8(File f, String text) throws IOException {
        File parent = f.getParentFile();
        if (parent != null) parent.mkdirs();
        try (FileOutputStream out = new FileOutputStream(f)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
        }
    }
}
