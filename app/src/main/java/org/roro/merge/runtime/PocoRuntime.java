package org.roro.merge.runtime;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.BatteryManager;

import java.io.File;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.roro.merge.runtime.Core;
import org.roro.merge.runtime.MiniJson;

/** POCO co-processor runtime entry point (standalone module, merge-ready
 *  for roro-node later; nothing here touches the node app itself).
 *
 *  executeShaderJob: verify bundle sha256 -> guards -> resolve resident
 *  stills -> GLES shader chain on Adreno -> MediaCodec hardware encode
 *  -> result report JSON with provider + output sha256.
 *
 *  ONNX/QNN is an honest stub: no inference is faked. It reports
 *  "unavailable: onnxruntime-qnn not bundled" until the merge build
 *  adds the ORT Android AAR + QNN libraries (see README checklist). */
public final class PocoRuntime {
    private PocoRuntime() {}

    public static final class Battery {
        public double tempC = 25.0;
        public int levelPct = 100;
        public boolean charging = true;
    }

    public static Battery readBattery(Context ctx) {
        Battery b = new Battery();
        Intent intent = ctx.registerReceiver(null,
                new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (intent != null) {
            b.tempC = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 250) / 10.0;
            int level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
            int scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1);
            if (level >= 0 && scale > 0) b.levelPct = level * 100 / scale;
            int plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0);
            b.charging = plugged != 0;
        }
        return b;
    }

    /** Run one shader-fx / scene-render bundle. Returns the report map;
     *  also writes report.json next to the output mp4. */
    public static Map<String, Object> executeShaderJob(Context ctx,
            File bundleDir, File cacheRoot, File outMp4) throws Exception {
        long t0 = System.currentTimeMillis();
        Core.JobManifest job = Core.JobManifest.parse(
                Core.readUtf8(new File(bundleDir, "manifest.json")));

        List<String> bundleProblems =
                Core.ResidentCache.verifyBundle(bundleDir, job);
        if (!bundleProblems.isEmpty())
            throw new IllegalStateException("bundle verify failed: "
                    + bundleProblems);

        Battery battery = readBattery(ctx);
        String guard = Core.Guards.from(job.guards).check(
                battery.tempC, battery.levelPct, battery.charging, 0, false);
        if (!"ok".equals(guard))
            throw new IllegalStateException("guard: " + guard);

        Core.ResidentCache cache = new Core.ResidentCache(cacheRoot);
        File fromFile = cache.resolve(job.fromAsset);
        File toFile = job.toAsset.isEmpty() ? fromFile : cache.resolve(job.toAsset);
        if (fromFile == null)
            throw new IllegalStateException("resident asset missing: "
                    + job.fromAsset + " (sync it first)");
        if (toFile == null)
            throw new IllegalStateException("resident asset missing: " + job.toAsset);

        List<String> shaderNames = job.shaderFiles();
        List<String> shaderSources = new ArrayList<>();
        for (String name : shaderNames) {
            String src = Core.readUtf8(new File(bundleDir, name));
            List<String> p = Core.validateShader(src);
            if (!p.isEmpty())
                throw new IllegalStateException(name + " invalid: " + p);
            shaderSources.add(src);
        }

        Bitmap from = BitmapFactory.decodeFile(fromFile.getAbsolutePath());
        Bitmap to = BitmapFactory.decodeFile(toFile.getAbsolutePath());
        if (from == null)
            throw new IllegalStateException("cannot decode still " + fromFile
                    + " (video resident assets not in this version)");

        MediaCodecEncoder.Spec spec = new MediaCodecEncoder.Spec();
        spec.width = job.width;
        spec.height = job.height;
        spec.fps = job.fps;
        spec.bitrateBps = (int) MiniJson.num(job.raw, "bitrate_bps", 8_000_000);
        if ("hevc".equals(MiniJson.str(job.raw, "codec", "h264")))
            spec.mime = android.media.MediaFormat.MIMETYPE_VIDEO_HEVC;

        MediaCodecEncoder encoder = new MediaCodecEncoder(spec, outMp4);
        EglCore egl = new EglCore();
        ShaderFxRenderer renderer = new ShaderFxRenderer(job.width, job.height);
        try {
            egl.init(encoder.prepare(), job.width, job.height);
            renderer.prepare(shaderNames, shaderSources, from, to);
            long frameNs = 1_000_000_000L / job.fps;
            for (int frame = 0; frame < job.frames; frame++) {
                double progress = job.frames <= 1 ? 1.0
                        : (double) frame / (job.frames - 1);
                renderer.renderFrame(progress, frame / (double) job.fps,
                        job.params);
                egl.swap(frame * frameNs);
                encoder.drain(false);
            }
            encoder.finish();
        } finally {
            try { renderer.release(); } catch (Exception ignored) {}
            egl.release();
            encoder.release();
            if (from != null) from.recycle();
            if (to != null && to != from) to.recycle();
        }

        Battery after = readBattery(ctx);
        Map<String, Object> output = new LinkedHashMap<>();
        output.put("name", outMp4.getName());
        output.put("bytes", outMp4.length());
        output.put("sha256", Core.sha256(outMp4));
        List<Map<String, Object>> outputs = new ArrayList<>();
        outputs.add(output);

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("job_id", job.jobId);
        report.put("job_type", job.jobType);
        report.put("provider_requested", job.provider);
        report.put("provider_used", "adreno-gles3+snapdragon-vpu");
        report.put("wall_ms", System.currentTimeMillis() - t0);
        report.put("frames", job.frames);
        report.put("battery_temp_c", after.tempC);
        report.put("battery_level_pct", after.levelPct);
        report.put("charging", after.charging);
        report.put("outputs", outputs);
        Map<String, Object> validation = Core.validateReport(
                "adreno-gles3", "adreno-gles3", after.tempC, outputs);
        report.put("validation", validation);
        Core.writeUtf8(new File(outMp4.getParentFile(), "report.json"),
                MiniJson.write(report));
        return report;
    }

    /** ONNX Runtime + QNN: interface only in this standalone module.
     *  Returns an honest unavailable report; never fakes inference. */
    public static Map<String, Object> onnxStatus() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("provider", "qnn-gpu>qnn-htp>nnapi>cpu(report!)");
        s.put("status", "unavailable: onnxruntime-qnn not bundled in v95 module");
        s.put("first_candidate", "AnimeGAN 8.6MB 512px (v92 ranking)");
        s.put("merge_step", "add ORT Android AAR + QNN libs, implement "
                + "session with QNN EP, benchmark same-image vs VM CPU");
        return s;
    }
}
