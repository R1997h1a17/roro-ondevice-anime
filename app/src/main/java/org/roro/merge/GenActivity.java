package org.roro.merge;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Color;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Debug;
import android.os.PowerManager;
import android.net.Uri;
import android.content.ContentValues;
import android.os.Environment;
import android.provider.MediaStore;
import java.io.OutputStream;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.ImageView;
import android.widget.EditText;
import android.graphics.Bitmap;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Roro Gen v1.6.5 — provider benchmark for the Flow/Higgsfield-like generator
 * on Adreno/Snapdragon (POCO F4, Adreno 650).
 *
 * CPU-only ONNX Runtime benchmark + NCNN Vulkan real AnimeGAN model.
 * NNAPI IS BANNED on POCO: confirmed 2026-12-20, one AnimeGAN NNAPI run
 * killed the roro-node control service and tunnels after ~20s despite
 * RAM expansion. No NNAPI code path remains in this app.
 * Thermal guard: ease at 40C, stop at 42C (battery temp).
 */
public class GenActivity extends Activity {
    private TextView log;
    private final StringBuilder report = new StringBuilder();
    private volatile boolean running = false;
    private ImageView preview;
    private int pickMode = 0; // 0=unet.onnx 1=unet.ncnn.bin
    // v1.6.5: selectable steps + preset prompt embeddings (computed on
    // VM; on-device text encoding not shipped: text int8 is 123MB
    // external, corr 0.978 vs fp16, untested on POCO).
    private int selSteps = 8;
    private int selPreset = 0;
    private TextView estLabel;
    private EditText promptField;
    private Uri lastImageUri;
    private static final String[] PRESET_NAMES = {
        "مقاتلة رمح عند الغروب", "ساموراي في غابة خيزران", "فتاة سحرية وردية",
        "فتاة سايبربانك نيون", "طيّارة ميكا", "روح غابة مضيئة"};
    private static final String[] PRESET_PROMPTS = {
        "anime keyframe, original young swordswoman with silver twin braids and teal eyes, dynamic battle pose holding a glowing spear, rooftop at sunset, dramatic clouds, clean cel shading, detailed face, no text",
        "anime keyframe, lone samurai with katana in bamboo forest, morning mist, falling sakura petals, clean cel shading, detailed face, no text",
        "anime keyframe, magical girl with pink hair and star wand, sparkling night sky, floating ribbons, clean cel shading, detailed face, no text",
        "anime keyframe, cyberpunk girl with neon jacket in rainy neon city street at night, reflections, clean cel shading, detailed face, no text",
        "anime keyframe, young mecha pilot in white and red suit standing before a giant robot hangar, dramatic light, clean cel shading, detailed face, no text",
        "anime keyframe, forest spirit girl with antlers and glowing green dress among ancient trees and fireflies, clean cel shading, detailed face, no text"};
    private String estText() {
        // measured POCO v1.6.4: load ~0.7s, step ~1.65s, VAE ~3.5s,
        // plus 3s cooldown between steps and before VAE.
        double sec = 0.7 + selSteps * 1.65 + (selSteps - 1) * 3 + 3 + 3.5;
        return "الخطوات: " + selSteps + " | الموجّه: " + PRESET_NAMES[selPreset]
            + " | زمن تقديري قبل التوليد: ~" + Math.round(sec) + " ثانية"
            + " (منها تهدئة 3 ثوانٍ بين الخطوات)";
    }
    private void refreshEst() {
        if (estLabel != null) estLabel.setText(estText());
        if (promptField != null) promptField.setText(PRESET_PROMPTS[selPreset]);
    }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        // v1.6.4: whole UI scrollable (v1.6.3 CPU buttons were below
        // screen and root was not scrollable, so they were unreachable).
        ScrollView rootScroll = new ScrollView(this);
        rootScroll.setFillViewport(true);
        rootScroll.setBackgroundColor(Color.rgb(16, 18, 28));
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.rgb(16, 18, 28));
        root.setPadding(36, 48, 36, 36);
        rootScroll.addView(root);

        TextView title = new TextView(this);
        title.setText("رورو جين — قياس المولّد على Adreno");
        title.setTextColor(Color.WHITE);
        title.setTextSize(22);
        title.setGravity(Gravity.CENTER);
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText("التوليد CPU فقط — NNAPI وVulkan ممنوعان في مسار التوليد (Vulkan DDIM انهار على POCO)\nحارس حرارة: تهدئة قرب 40° وإيقاف عند 42°");
        sub.setTextColor(Color.rgb(170, 180, 200));
        sub.setTextSize(13);
        sub.setGravity(Gravity.CENTER);
        sub.setPadding(0, 12, 0, 24);
        root.addView(sub);

        // v1.6.4: CPU isolation/full-generation first, visible without
        // scrolling (Vulkan DDIM step crashed on POCO; CPU load was light).
        estLabel = new TextView(this);
        estLabel.setTextColor(Color.rgb(190, 220, 255));
        estLabel.setTextSize(14);
        estLabel.setGravity(Gravity.CENTER);
        estLabel.setPadding(0, 8, 0, 12);
        root.addView(estLabel);
        LinearLayout stepsRow = new LinearLayout(this);
        stepsRow.setOrientation(LinearLayout.HORIZONTAL);
        final int[] stepOpts = {4, 8, 12, 20};
        for (int si = 0; si < stepOpts.length; si++) {
            final int sv = stepOpts[si];
            Button sb = button(sv + " خطوات");
            sb.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1f));
            sb.setOnClickListener(new View.OnClickListener() {
                public void onClick(View v) { selSteps = sv; refreshEst(); }
            });
            stepsRow.addView(sb);
        }
        root.addView(stepsRow);
        Button btnPreset = button("تغيير الموجّه الجاهز (6 موجّهات محسوبة مسبقاً)");
        btnPreset.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) {
                selPreset = (selPreset + 1) % PRESET_NAMES.length; refreshEst();
            }
        });
        root.addView(btnPreset);
        promptField = new EditText(this);
        promptField.setTextColor(Color.WHITE);
        promptField.setTextSize(13);
        promptField.setHint("Prompt (English)");
        root.addView(promptField);
        TextView promptNote = new TextView(this);
        promptNote.setText("حد صريح: النص قابل للتحرير للعرض/الحفظ في التقرير، لكن التوليد يستخدم تضمين الموجّه الجاهز المختار — ترميز نص حر على الجهاز غير مضمّن بعد (نموذجه 123MB وغير مختبر).");
        promptNote.setTextColor(Color.rgb(170, 180, 200));
        promptNote.setTextSize(12);
        promptNote.setPadding(0, 4, 0, 12);
        root.addView(promptNote);
        Button btnShareImg = button("مشاركة الصورة الأصلية (من Downloads/roro-gen)");
        btnShareImg.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { shareImage(); }
        });
        root.addView(btnShareImg);
        refreshEst();

        Button btnStepCpuTop = button("عزل 4: خطوة DDIM واحدة — CPU int8 احتياطي");
        btnStepCpuTop.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(9); }
        });
        root.addView(btnStepCpuTop);

        Button btnGenCpuTop = button("توليد كامل 384×256 — CPU int8 (الخطوات والموجّه المختاران أعلاه)");
        btnGenCpuTop.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(10); }
        });
        root.addView(btnGenCpuTop);

        Button btnGenOnnxTop = button("توليد كامل 384×256 — ONNX الأصلي CPU (الخطوات والموجّه المختاران)");
        btnGenOnnxTop.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(11); }
        });
        root.addView(btnGenOnnxTop);

        Button btnLoadCpuTop = button("عزل 3: تحميل UNet فقط — CPU int8 احتياطي");
        btnLoadCpuTop.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(8); }
        });
        root.addView(btnLoadCpuTop);

        Button btnShareTop = button("مشاركة / تصدير التقرير");
        btnShareTop.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { shareReport(); }
        });
        root.addView(btnShareTop);

        Button btnCopyTop = button("نسخ التقرير للحافظة");
        btnCopyTop.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { copyReport(); }
        });
        root.addView(btnCopyTop);

        Button btnAnimeC = button("قياس AnimeGAN — CPU فقط (تشغيلان)");
        btnAnimeC.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(0); }
        });
        root.addView(btnAnimeC);

        Button btnUnetC = button("قياس خطوة UNet — CPU فقط (خطوة واحدة)");
        btnUnetC.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(1); }
        });
        root.addView(btnUnetC);

        Button btnNcnn = button("قياس NCNN Vulkan — هيكل Adreno (خطوة واحدة)");
        btnNcnn.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(2); }
        });
        root.addView(btnNcnn);

        Button btnNcnnAnime = button("NCNN Vulkan — AnimeGAN (نموذج حقيقي)");
        btnNcnnAnime.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(3); }
        });
        root.addView(btnNcnnAnime);

        Button btnNodeBin = button("استيراد عبر العقدة (خادم محلي localhost:18766)");
        btnNodeBin.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { startNodeImport(); }
        });
        root.addView(btnNodeBin);

        Button btnAutoBin = button("استيراد النموذج تلقائياً من التنزيلات (فحص مباشر)");
        btnAutoBin.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { pickMode = 1; autoImportBin(); }
        });
        root.addView(btnAutoBin);

        Button btnTreeBin = button("اختيار مجلد التنزيلات مرة واحدة ثم استيراد تلقائي");
        btnTreeBin.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { pickMode = 1; pickTree(); }
        });
        root.addView(btnTreeBin);

        Button btnImportBin = button("استيراد unet int8 بمنتقي ملفات بديل");
        btnImportBin.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { pickMode = 1; pickUnet(); }
        });
        root.addView(btnImportBin);

        Button btnVae = button("اختبار فك VAE فقط — CPU آمن (كامن اصطناعي)");
        btnVae.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { start(4); }
        });
        root.addView(btnVae);


        // v1.6.3 stage isolation after v1.6.2 native generation crash:
        // load-only and one-step buttons, Vulkan and CPU separately.





        preview = new ImageView(this);
        preview.setAdjustViewBounds(true);
        root.addView(preview);

        Button btnShare = button("مشاركة / تصدير التقرير");
        btnShare.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { shareReport(); }
        });
        root.addView(btnShare);

        Button btnImport = button("استيراد unet.onnx من التنزيلات / اختيار ملف");
        btnImport.setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) { pickUnet(); }
        });
        root.addView(btnImport);

        log = new TextView(this);
        log.setTextColor(Color.rgb(220, 230, 245));
        log.setTextSize(13);
        log.setPadding(8, 24, 8, 8);
        root.addView(log);
        setContentView(rootScroll);

        append("الجهاز: " + Build.MANUFACTURER + " " + Build.MODEL
                + " | Android " + Build.VERSION.RELEASE
                + " | " + Build.SOC_MODEL);
        append(batteryLine());
        append("UNet خارجي متوقع في: " + unetFile().getAbsolutePath()
                + (unetFile().exists() ? " (موجود)" : " (غير موجود بعد)"));
        // v1.3: NO auto-run, NO NNAPI. Auto-running heavy benches at launch
        // spiked CPU/RAM and likely got the node/accessibility killed by
        // MIUI under memory pressure. Explicit button press only.
        append("جاهز. لا قياس تلقائي — اضغط زر مزوّد واحد فقط، وانتظر التهدئة بين التشغيلات.");
    }

    private Button button(String text) {
        Button btn = new Button(this);
        btn.setText(text);
        btn.setTextSize(14);
        btn.setPadding(16, 10, 16, 10);
        btn.setMinHeight(0);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.bottomMargin = 10;
        btn.setLayoutParams(lp);
        return btn;
    }

    private File unetFile() {
        File internal = new File(getFilesDir(), "unet.onnx");
        if (internal.exists()) return internal;
        File ext = getExternalFilesDir(null);
        File external = new File(ext, "unet.onnx");
        if (external.exists()) return external;
        // Shared Downloads: readable only if the system allows it; the
        // SAF picker below is the reliable no-permission route.
        File dl = new File(android.os.Environment.getExternalStoragePublicDirectory(
                android.os.Environment.DIRECTORY_DOWNLOADS), "unet.onnx");
        if (dl.canRead()) return dl;
        return internal;
    }

    private static final int REQ_PICK_UNET = 41;

    /** System file picker (SAF): no storage permission needed. The user
        picks unet.onnx from Downloads; we copy it into app-private
        storage where ORT can read it and the node never needs access. */
    private void pickUnet() {
        // v1.6.1: ACTION_GET_CONTENT + */* and NO EXTRA_MIME_TYPES.
        // v1.6 OPEN_DOCUMENT with EXTRA_MIME_TYPES incl. */* showed the
        // .bin in Downloads but tapping it never selected it on POCO.
        Intent i = new Intent(Intent.ACTION_GET_CONTENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        try {
            startActivityForResult(i, REQ_PICK_UNET);
        } catch (Exception e) {
            append("تعذر فتح منتقي الملفات: " + e.getMessage());
        }
    }

    private static final int REQ_PICK_TREE = 42;

    private void pickTree() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        try { startActivityForResult(i, REQ_PICK_TREE); }
        catch (Exception e) { append("تعذر فتح منتقي المجلد: " + e.getMessage()); }
    }

    /** Direct scan of well-known locations (no permission; works only
        where Android lets us read). Fallback routes: folder tree, picker. */
    private void autoImportBin() {
        if (running) { append("قياس آخر شغال، انتظر."); return; }
        running = true;
        new Thread(new Runnable() { public void run() {
            try {
                String[] names = {"unet-int8.ncnn.bin", "unet.ncnn.bin"};
                java.util.List<File> dirs = new ArrayList<File>();
                dirs.add(android.os.Environment.getExternalStoragePublicDirectory(
                        android.os.Environment.DIRECTORY_DOWNLOADS));
                File ext = getExternalFilesDir(null);
                if (ext != null) dirs.add(ext);
                for (File d : dirs) for (String n : names) {
                    File f = new File(d, n);
                    append("فحص: " + f.getAbsolutePath()
                            + " موجود=" + f.exists() + " يُقرأ=" + f.canRead());
                    if (f.exists() && f.canRead() && f.length() > 10L * 1048576) {
                        importUnet(Uri.fromFile(f));
                        return;
                    }
                }
                append("لم أجد نموذجاً قابلاً للقراءة مباشرة — جرّب زر مجلد التنزيلات.");
                saveReport("auto-import-miss");
            } catch (Exception e) {
                append("خطأ الاستيراد التلقائي: " + e.getMessage());
            } finally { running = false; }
        } }).start();
    }

    /** Folder-tree grant: list children, auto-pick largest unet*.bin. */
    private void importFromTree(Uri treeUri) throws Exception {
        String treeId = android.provider.DocumentsContract.getTreeDocumentId(treeUri);
        Uri children = android.provider.DocumentsContract
                .buildChildDocumentsUriUsingTree(treeUri, treeId);
        android.database.Cursor c = getContentResolver().query(children,
                new String[]{android.provider.DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                        android.provider.DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                        android.provider.DocumentsContract.Document.COLUMN_SIZE},
                null, null, null);
        String bestId = null, bestName = null; long bestSize = 0;
        if (c != null) {
            while (c.moveToNext()) {
                String id = c.getString(0), name = c.getString(1);
                long size = c.isNull(2) ? 0 : c.getLong(2);
                if (name != null) append("  في المجلد: " + name + " (" + (size / 1048576) + "MB)");
                if (name != null && name.toLowerCase().endsWith(".bin")
                        && name.toLowerCase().contains("unet") && size > bestSize) {
                    bestId = id; bestName = name; bestSize = size;
                }
            }
            c.close();
        }
        if (bestId == null) throw new Exception("لا ملف unet*.bin في المجلد المختار");
        append("اخترت تلقائياً: " + bestName + " (" + (bestSize / 1048576) + "MB)");
        Uri doc = android.provider.DocumentsContract
                .buildDocumentUriUsingTree(treeUri, bestId);
        importUnet(doc);
    }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null || data.getData() == null) {
            if (req == REQ_PICK_UNET || req == REQ_PICK_TREE) append("لم يُختر شيء.");
            return;
        }
        final Uri uri = data.getData();
        final boolean isTree = req == REQ_PICK_TREE;
        if (!isTree && req != REQ_PICK_UNET) return;
        if (running) { append("قياس آخر شغال، انتظر ثم أعد الاستيراد."); return; }
        running = true;
        new Thread(new Runnable() {
            public void run() {
                try {
                    if (isTree) importFromTree(uri); else importUnet(uri);
                } catch (Exception e) {
                    append("خطأ الاستيراد: " + e.getClass().getSimpleName()
                            + ": " + e.getMessage());
                } finally {
                    running = false;
                }
            }
        }).start();
    }

    private void importUnet(Uri uri) throws Exception {
        String fname = pickMode == 1 ? "unet.ncnn.bin" : "unet.onnx";
        File dst = new File(getFilesDir(), fname);
        File tmp = new File(getFilesDir(), fname + ".part");
        append("جارٍ نسخ النموذج إلى تخزين التطبيق الخاص…");
        InputStream in = getContentResolver().openInputStream(uri);
        if (in == null) throw new Exception("تعذر فتح الملف المختار");
        FileOutputStream out = new FileOutputStream(tmp);
        byte[] buf = new byte[1 << 20];
        long total = 0; int n; long lastLog = 0;
        while ((n = in.read(buf)) > 0) {
            out.write(buf, 0, n);
            total += n;
            if (total - lastLog >= 50L * 1048576) {
                lastLog = total;
                append("  نُسخ " + (total / 1048576) + "MB…");
            }
        }
        in.close(); out.close();
        if (total < 10L * 1048576) {
            tmp.delete();
            throw new Exception("الملف صغير جداً (" + total + " بايت) — هل اخترت الملف الصحيح؟");
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) throw new Exception("تعذر تثبيت الملف المنسوخ");
        append("✅ استُورد النموذج: " + (total / 1048576) + "MB في "
                + dst.getAbsolutePath());
        append(batteryLine());
        append("الآن اضغط زر قياس UNet لمزوّد واحد فقط.");
        append(batteryLine());
        append(memLine());
        saveReport("unet-import");
    }

    private void append(final String line) {
        report.append(line).append('\n');
        runOnUiThread(new Runnable() {
            public void run() { log.setText(report.toString()); }
        });
    }

    private float batteryTempC() {
        Intent i = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (i == null) return -1;
        return i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) / 10f;
    }

    private String batteryLine() {
        Intent i = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (i == null) return "البطارية: غير متاحة";
        int level = i.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
        int scale = i.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
        int status = i.getIntExtra(BatteryManager.EXTRA_STATUS, -1);
        boolean charging = status == BatteryManager.BATTERY_STATUS_CHARGING
                || status == BatteryManager.BATTERY_STATUS_FULL;
        int thermal = -1;
        if (Build.VERSION.SDK_INT >= 29) {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            if (pm != null) thermal = pm.getCurrentThermalStatus();
        }
        return "البطارية: " + (level * 100 / Math.max(1, scale)) + "%"
                + (charging ? " (يشحن)" : " (لا يشحن)")
                + " | حرارة البطارية: " + batteryTempC() + "°"
                + " | حالة حرارية: " + thermal;
    }

    private String memLine() {
        ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        if (am != null) am.getMemoryInfo(mi);
        long pssKb = Debug.getPss();
        return "ذاكرة الجهاز المتاحة: " + (mi.availMem / 1048576) + "MB"
                + " | PSS التطبيق: " + (pssKb / 1024) + "MB";
    }

    /** Returns false when the thermal guard stops the run. */
    private boolean thermalGuard() throws Exception {
        float t = batteryTempC();
        if (t >= 42f) {
            append("⛔ حارس الحرارة: " + t + "° ≥ 42° — إيقاف القياس.");
            return false;
        }
        if (t >= 40f) {
            append("⏸ حارس الحرارة: " + t + "° قرب 40° — تهدئة 20 ثانية.");
            Thread.sleep(20000);
            if (batteryTempC() >= 42f) {
                append("⛔ ما زالت الحرارة ≥42° — إيقاف.");
                return false;
            }
        }
        return true;
    }

    private long availMemMb() {
        ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        if (am != null) am.getMemoryInfo(mi);
        return mi.availMem / 1048576;
    }

    /** Memory guard: refuse to start a heavy bench when free RAM is low,
        so MIUI LMK does not kill the node/accessibility service. */
    private boolean memGuard(boolean unet) {
        long avail = availMemMb();
        long need = unet ? 1200 : 800;
        append(memLine());
        if (avail < need) {
            append("⛔ ذاكرة متاحة " + avail + "MB أقل من حد الأمان " + need
                    + "MB — ألغي القياس حمايةً للعقدة. أغلق تطبيقات أو أعد المحاولة لاحقاً.");
            saveReport("refused-lowmem");
            return false;
        }
        if (avail < 1500) append("⚠️ ذاكرة متاحة قليلة (" + avail + "MB) — قياس خفيف واحد فقط.");
        return true;
    }

    private void shareImage() {
        if (lastImageUri == null) {
            append("لا صورة محفوظة في التنزيلات بعد — ولّد صورة أولاً.");
            return;
        }
        Intent i = new Intent(Intent.ACTION_SEND);
        i.setType("image/png");
        i.putExtra(Intent.EXTRA_STREAM, lastImageUri);
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try { startActivity(Intent.createChooser(i, "مشاركة الصورة")); }
        catch (Exception e) { append("تعذر مشاركة الصورة: " + e.getMessage()); }
    }

    private void copyReport() {
        saveReport("copy");
        try {
            android.content.ClipboardManager cm =
                (android.content.ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(
                android.content.ClipData.newPlainText("تقرير رورو جين", report.toString()));
            append("نُسخ التقرير للحافظة.");
        } catch (Exception e) { append("تعذر نسخ التقرير: " + e.getMessage()); }
    }

    private void shareReport() {
        saveReport("share");
        Intent i = new Intent(Intent.ACTION_SEND);
        i.setType("text/plain");
        i.putExtra(Intent.EXTRA_SUBJECT, "تقرير رورو جين");
        i.putExtra(Intent.EXTRA_TEXT, report.toString());
        try { startActivity(Intent.createChooser(i, "مشاركة التقرير")); }
        catch (Exception e) { append("تعذر فتح المشاركة: " + e.getMessage()); }
    }

    // mode: 0=AnimeGAN CPU, 1=UNet CPU, 2=NCNN Vulkan skeleton, 3=NCNN Vulkan AnimeGAN
    private void start(final int mode) {
        if (running) { append("قياس آخر شغال، انتظر."); return; }
        running = true;
        new Thread(new Runnable() {
            public void run() {
                try {
                    if (mode >= 5) { if (!genMemGuard()) return; }
                    else if (!memGuard(mode == 1)) return;
                    if (mode == 0) benchAnimeGan();
                    else if (mode == 1) benchUnet();
                    else if (mode == 2) benchNcnn();
                    else if (mode == 3) benchNcnnAnimeGan();
                    else if (mode == 4) benchVae();
                    else if (mode == 5) generate(true, 4, "gen-vulkan");
                    else if (mode == 6) generate(true, 0, "load-vulkan");
                    else if (mode == 7) generate(true, 1, "step-vulkan");
                    else if (mode == 8) generate(false, 0, "load-cpu");
                    else if (mode == 9) generate(false, 1, "step-cpu");
                    else if (mode == 11) generateOnnx();
                    else generate(false, selSteps, "gen-cpu");
                } catch (Throwable e) {
                    append("خطأ: " + e.getClass().getSimpleName() + ": " + e.getMessage()
                            + " | load: " + ncnnLoadError);
                } finally {
                    append(batteryLine());
                    append(memLine());
                    saveReport("mode" + mode);
                    running = false;
                }
            }
        }).start();
    }

    private byte[] readAsset(String name) throws Exception {
        InputStream in = getAssets().open(name);
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        byte[] buf = new byte[65536];
        int n;
        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        in.close();
        return out.toByteArray();
    }

    private byte[] readFile(File f) throws Exception {
        FileInputStream in = new FileInputStream(f);
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        byte[] buf = new byte[1 << 20];
        int n;
        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        in.close();
        return out.toByteArray();
    }

    /** Parse ORT profiling JSON for providers that actually ran nodes. */
    private String actualProviders(String profilePath) {
        try {
            String json = new String(readFile(new File(profilePath)), "UTF-8");
            Map<String, Integer> counts = new HashMap<String, Integer>();
            Matcher m = Pattern.compile("\"provider\"\\s*:\\s*\"([^\"]+)\"").matcher(json);
            while (m.find()) {
                String p = m.group(1);
                Integer c = counts.get(p);
                counts.put(p, c == null ? 1 : c + 1);
            }
            if (counts.isEmpty()) return "غير معروف (لا بيانات provider في البروفايل)";
            StringBuilder sb = new StringBuilder();
            for (Map.Entry<String, Integer> e : counts.entrySet()) {
                if (sb.length() > 0) sb.append(" + ");
                sb.append(e.getKey()).append("×").append(e.getValue());
            }
            return sb.toString();
        } catch (Exception e) {
            return "تعذر قراءة البروفايل: " + e.getMessage();
        }
    }

    private static class BenchResult {
        long createMs; List<Long> runs = new ArrayList<Long>();
        String providers; float checksum;
    }

    private BenchResult benchModel(byte[] model, Map<String, float[]> inputs,
                                   Map<String, long[]> shapes,
                                   int runs, String label) throws Exception {
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(2);
        String profilePrefix = new File(getCacheDir(),
                "prof-" + label + "-cpu").getAbsolutePath();
        opts.enableProfiling(profilePrefix);
        long t0 = System.nanoTime();
        OrtSession session = env.createSession(model, opts);
        BenchResult r = new BenchResult();
        r.createMs = (System.nanoTime() - t0) / 1000000;

        Map<String, OnnxTensor> tensors = new HashMap<String, OnnxTensor>();
        for (Map.Entry<String, float[]> e : inputs.entrySet()) {
            tensors.put(e.getKey(), OnnxTensor.createTensor(env,
                    FloatBuffer.wrap(e.getValue()), shapes.get(e.getKey())));
        }
        for (int i = 0; i < runs; i++) {
            if (!thermalGuard()) break;
            long s = System.nanoTime();
            OrtSession.Result out = session.run(tensors);
            long ms = (System.nanoTime() - s) / 1000000;
            r.runs.add(ms);
            Object v = out.get(0).getValue();
            r.checksum = checksum(v);
            out.close();
            append("  تشغيل " + (i + 1) + ": " + ms + "ms | " + batteryTempC() + "°");
            saveReport(label + "-stage");
            if (i + 1 < runs) Thread.sleep(3000); // cooldown between runs
        }
        String profilePath = session.endProfiling();
        r.providers = actualProviders(profilePath);
        for (OnnxTensor t : tensors.values()) t.close();
        session.close();
        opts.close();
        return r;
    }

    private float checksum(Object v) {
        if (v instanceof float[][][][]) {
            float[][][][] a = (float[][][][]) v;
            return a[0][0][0][0] + a[0][a[0].length - 1][a[0][0].length - 1][a[0][0][0].length - 1];
        }
        return Float.NaN;
    }

    private void printResult(String label, BenchResult r) {
        List<Long> sorted = new ArrayList<Long>(r.runs);
        Collections.sort(sorted);
        long median = sorted.isEmpty() ? -1 : sorted.get(sorted.size() / 2);
        append(label + ": إنشاء جلسة " + r.createMs + "ms | وسيط التشغيل "
                + median + "ms | كل التشغيلات " + r.runs);
        append("  المزوّد الفعلي (من البروفايل): " + r.providers);
        append("  checksum مخرج: " + r.checksum);
    }

    private void benchAnimeGan() throws Exception {
        append("— قياس AnimeGAN face_paint_512_v2 (MIT) 512×512 —");
        byte[] model = readAsset("animegan.onnx");
        append("حجم النموذج: " + (model.length / 1048576) + "MB");
        float[] input = new float[3 * 512 * 512];
        Random rnd = new Random(42);
        for (int i = 0; i < input.length; i++) input[i] = rnd.nextFloat() * 2f - 1f;
        Map<String, float[]> inputs = new HashMap<String, float[]>();
        inputs.put("input_image", input);
        Map<String, long[]> shapes = new HashMap<String, long[]>();
        shapes.put("input_image", new long[]{1, 3, 512, 512});

        int runs = availMemMb() < 1500 ? 1 : 2;
        append("CPU فقط (" + runs + " تشغيل، تهدئة 3 ثوانٍ بينهما):");
        printResult("AnimeGAN/CPU",
                benchModel(model, inputs, shapes, runs, "animegan"));
        append("ملاحظة: هاد قياس خطوة نموذج حقيقية، مو توليد فيديو Flow كامل.");
    }

    private void benchUnet() throws Exception {
        File f = unetFile();
        if (!f.exists()) {
            append("ملف UNet غير موجود: " + f.getAbsolutePath());
            append("ضع unet.onnx (~310MB) في مجلد التنزيلات ثم اضغط زر الاستيراد واختره، أو انسخه للمسار أعلاه.");
            return;
        }
        append("— قياس خطوة UNet tiny-sd int8، دفعة CFG=2، كامن 32×48 (صورة 256×384) —");
        byte[] model = readFile(f);
        append("حجم النموذج: " + (model.length / 1048576) + "MB");
        Random rnd = new Random(111);
        float[] sample = new float[2 * 4 * 32 * 48];
        for (int i = 0; i < sample.length; i++) sample[i] = (float) rnd.nextGaussian();
        float[] hidden = new float[2 * 77 * 768];
        for (int i = 0; i < hidden.length; i++) hidden[i] = (float) (rnd.nextGaussian() * 0.1);
        Map<String, float[]> inputs = new HashMap<String, float[]>();
        inputs.put("sample", sample);
        inputs.put("timestep", new float[]{500f});
        inputs.put("encoder_hidden_states", hidden);
        Map<String, long[]> shapes = new HashMap<String, long[]>();
        shapes.put("sample", new long[]{2, 4, 32, 48});
        shapes.put("timestep", new long[]{});
        shapes.put("encoder_hidden_states", new long[]{2, 77, 768});

        append("CPU فقط (خطوة واحدة):");
        printResult("UNet/CPU",
                benchModel(model, inputs, shapes, 1, "unet"));
        append("مرجع VM CPU: ~3.7 ثانية/خطوة، 16 خطوة = 58.9 ث، صورة كاملة ~68 ث.");
    }

    static String ncnnLoadError = null;
    static {
        try { System.loadLibrary("roro_ncnn"); }
        catch (Throwable t) { ncnnLoadError = String.valueOf(t); }
    }
    private native String ncnnVulkanBench();
    private native String ncnnAnimeGanLoad(android.content.res.AssetManager mgr, int size);
    private native String ncnnAnimeGanRun();
    private native void ncnnAnimeGanRelease();

    private native String ncnnGenLoadUnet(android.content.res.AssetManager mgr, String binPath, boolean useVulkan, String embAsset);
    private native void ncnnGenInitLatent(int seed);
    private native String ncnnGenStep(int step, int total, float cfg);
    private native void ncnnGenReleaseUnet();
    private native byte[] ncnnVaeDecode(android.content.res.AssetManager mgr, boolean synthetic);
    private native void ncnnGenSetLatent(float[] latent);
    private native String ncnnGenLastReport();

    private boolean genMemGuard() {
        long avail = availMemMb();
        append(memLine());
        if (avail < 1600) {
            append("⛔ توليد: ذاكرة متاحة " + avail + "MB أقل من حد الأمان 1600MB"
                    + " — ألغي حمايةً للعقدة/التحكم (UNet bin int8 ‏325MB + PSS).");
            saveReport("gen-refused-lowmem");
            return false;
        }
        return true;
    }

    private void showRgb(byte[] rgb, String name) throws Exception {
        int W = 384, H = 256;
        Bitmap bmp = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888);
        int[] px = new int[W * H];
        for (int i = 0; i < W * H; i++) {
            int r = rgb[i * 3] & 0xff, g = rgb[i * 3 + 1] & 0xff, b = rgb[i * 3 + 2] & 0xff;
            px[i] = 0xff000000 | (r << 16) | (g << 8) | b;
        }
        bmp.setPixels(px, 0, W, 0, 0, W, H);
        File dir = getExternalFilesDir(android.os.Environment.DIRECTORY_PICTURES);
        if (dir == null) dir = getFilesDir();
        File out = new File(dir, name);
        FileOutputStream fos = new FileOutputStream(out);
        bmp.compress(Bitmap.CompressFormat.PNG, 100, fos);
        fos.close();
        append("حُفظت الصورة: " + out.getAbsolutePath());
        // v1.6.5: original PNG also to Downloads/roro-gen via
        // MediaStore (no storage permission, Android 10+) so the
        // original file returns, not a preview crop.
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Downloads.DISPLAY_NAME, name);
                cv.put(MediaStore.Downloads.MIME_TYPE, "image/png");
                cv.put(MediaStore.Downloads.RELATIVE_PATH,
                        Environment.DIRECTORY_DOWNLOADS + "/roro-gen");
                cv.put(MediaStore.Downloads.IS_PENDING, 1);
                Uri uri = getContentResolver().insert(
                        MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
                if (uri != null) {
                    OutputStream os = getContentResolver().openOutputStream(uri);
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, os);
                    os.close();
                    cv.clear();
                    cv.put(MediaStore.Downloads.IS_PENDING, 0);
                    getContentResolver().update(uri, cv, null, null);
                    lastImageUri = uri;
                    append("حُفظت الصورة الأصلية في Downloads/roro-gen/" + name);
                } else append("تعذر حفظ الصورة في التنزيلات (uri فارغ).");
            }
        } catch (Exception e) {
            append("تعذر حفظ الصورة في التنزيلات: " + e.getMessage());
        }
        final Bitmap fb = bmp;
        runOnUiThread(new Runnable() { public void run() { preview.setImageBitmap(fb); } });
    }


    /** v1.6.2: every native call goes through a guard. A failed
        System.loadLibrary must never crash the app (v1.6.1 VAE crash:
        ncnnGenLastReport() was called outside try after dlopen failed). */
    private boolean ncnnReady(String stage) {
        if (ncnnLoadError != null) {
            append("⛔ المكتبة الأصلية لم تُحمَّل (" + stage + "): " + ncnnLoadError);
            saveReport("ncnn-load-failed");
            return false;
        }
        return true;
    }

    private String safeLastReport() {
        if (ncnnLoadError != null) return "تقرير أصلي غير متاح: " + ncnnLoadError;
        try { return ncnnGenLastReport(); }
        catch (Throwable t) { return "تعذر قراءة التقرير الأصلي: " + t; }
    }

    private NodeImportServer nodeServer;

    /** v1.6.2 import without picker: loopback HTTP server; the node app
        on this phone POSTs the bin from its inbox locally. */
    private void startNodeImport() {
        if (running) { append("شغل آخر جارٍ، انتظر."); return; }
        running = true;
        new Thread(new Runnable() { public void run() {
            try {
                append(memLine());
                append(batteryLine());
                File dst = new File(getFilesDir(), "unet.ncnn.bin");
                nodeServer = new NodeImportServer(dst, new NodeImportServer.Log() {
                    public void log(String line) { append(line); }
                });
                append("من العقدة على نفس الجهاز أرسل: POST http://127.0.0.1:"
                        + NodeImportServer.PORT + "/unet-int8.ncnn.bin"
                        + " مع X-Roro-Import: 1 وX-Sha256 (اختياري). مهلة 15 دقيقة.");
                saveReport("node-import-waiting");
                boolean ok = nodeServer.serveOnce(15L * 60 * 1000);
                append(ok ? "✅ اكتمل الاستيراد عبر العقدة — الآن زر التوليد."
                          : "لم يكتمل الاستيراد عبر العقدة.");
                append(memLine());
                saveReport("node-import");
            } catch (Throwable t) {
                append("خطأ استيراد العقدة: " + t);
            } finally { running = false; }
        } }).start();
    }

    private void benchVae() throws Exception {
        append("— اختبار فك VAE TAESD فقط عبر NCNN CPU آمن (كامن اصطناعي) —");
        if (!ncnnReady("VAE")) return;
        if (!thermalGuard()) return;
        append("حفظ تقرير قبل النداء الأصلي…");
        saveReport("vae-before");
        byte[] rgb = null;
        try {
            rgb = ncnnVaeDecode(getAssets(), true);
        } catch (Throwable t) {
            append("خطأ VAE: " + t + " | load: " + ncnnLoadError);
        }
        append(safeLastReport());
        if (rgb != null) showRgb(rgb, "roro-gen-vae-test.png");
        else append("VAE لم يُنتج صورة — راجع التقرير أعلاه.");
        saveReport("vae-test");
    }

    private void safeReleaseUnet() {
        if (ncnnLoadError != null) return;
        try { ncnnGenReleaseUnet(); } catch (Throwable ignored) { }
    }

    /** v1.6.3 stage-isolated generation. stepsLimit: 0=load only,
        1=one DDIM step, 4=full generation + VAE. A report is flushed
        (app files + Downloads/roro-gen via MediaStore) BEFORE and AFTER
        every native call, so a native crash leaves a readable trace of
        the exact stage that died (v1.6.2 crash stage was unreadable). */
    private void stageMark(String tag, String phase) {
        append("[" + tag + "] " + phase + " | " + batteryLine());
        append(memLine());
        saveReport(tag + "-" + phase);
    }

    private void generate(boolean vulkan, int stepsLimit, String tag) throws Exception {
        String route = vulkan ? "Vulkan int8" : "CPU int8 احتياطي";
        append("— [" + tag + "] UNet عبر " + route + "، خطوات=" + stepsLimit
                + " (tiny-sd، تجريبي) —");
        File bin = new File(getFilesDir(), "unet.ncnn.bin");
        if (!bin.exists()) {
            append("⛔ unet.ncnn.bin int8 غير مستورد بعد (325MB). استورده أولاً (منتقي الملفات).");
            saveReport(tag + "-no-bin");
            return;
        }
        append("حجم UNet bin: " + (bin.length() / 1048576) + "MB");
        if (!ncnnReady(tag)) return;
        if (!thermalGuard()) return;
        stageMark(tag, "before-load");
        try {
            append(ncnnGenLoadUnet(getAssets(), bin.getAbsolutePath(), vulkan, "prompts/p" + selPreset + ".f16"));
        } catch (Throwable t) {
            append("خطأ تحميل UNet الأصلي: " + t + " | " + safeLastReport());
            stageMark(tag, "load-failed");
            safeReleaseUnet();
            return;
        }
        stageMark(tag, "after-load");
        if (stepsLimit == 0) {
            stageMark(tag, "before-release");
            safeReleaseUnet();
            stageMark(tag, "done-load-only");
            append("✅ [" + tag + "] تحميل فقط نجح وحُرّر النموذج. لا خطوة DDIM.");
            return;
        }
        stageMark(tag, "before-init-latent");
        try { ncnnGenInitLatent(111); }
        catch (Throwable t) {
            append("خطأ تهيئة الكامن: " + t);
            stageMark(tag, "init-failed");
            safeReleaseUnet();
            return;
        }
        stageMark(tag, "after-init-latent");
        // v1.6.5: stepsLimit 1 = isolation step on 4-step schedule;
        // >=4 = full generation with that many DDIM steps.
        int steps = stepsLimit == 1 ? 4 : stepsLimit;
        append("توليد: خطوات=" + steps + " موجّه=" + PRESET_NAMES[selPreset]
                + " | " + estText());
        if (promptField != null) append("نص الموجّه المعروض: " + promptField.getText());
        for (int i = 0; i < stepsLimit; i++) {
            if (!thermalGuard()) { safeReleaseUnet(); return; }
            stageMark(tag, "before-step" + (i + 1));
            try {
                append(ncnnGenStep(i, steps, 7.0f));
            } catch (Throwable t) {
                append("خطأ خطوة أصلية " + (i + 1) + ": " + t
                        + " | " + safeLastReport());
                stageMark(tag, "step" + (i + 1) + "-failed");
                safeReleaseUnet();
                return;
            }
            stageMark(tag, "after-step" + (i + 1));
            if (i + 1 < stepsLimit) Thread.sleep(3000);
        }
        stageMark(tag, "before-release");
        safeReleaseUnet();
        stageMark(tag, "after-release");
        if (stepsLimit < steps) {
            append("✅ [" + tag + "] خطوة واحدة نجحت وحُرّر النموذج. لا VAE في هذا العزل.");
            return;
        }
        append("حُرّر UNet قبل VAE (مكون واحد كل مرة). تهدئة 3 ثوانٍ…");
        Thread.sleep(3000);
        if (!thermalGuard()) return;
        stageMark(tag, "before-vae");
        byte[] rgb = null;
        try { rgb = ncnnVaeDecode(getAssets(), false); }
        catch (Throwable t) { append("خطأ VAE بعد التوليد: " + t); }
        append(safeLastReport());
        stageMark(tag, "after-vae");
        if (rgb != null) showRgb(rgb, "roro-gen-anime-" + tag + ".png");
        stageMark(tag, "done");
    }


    private static float halfToFloat(int h) {
        int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
        float v;
        if (exp == 0) v = frac * 5.9604645e-8f;
        else if (exp == 31) v = frac == 0 ? Float.POSITIVE_INFINITY : Float.NaN;
        else v = (float) Math.pow(2.0, exp - 15) * (1.0f + frac / 1024.0f);
        return sign == 1 ? -v : v;
    }

    /** v1.6.6: full generation with ORIGINAL tiny-sd ONNX weights via
        ONNX Runtime CPU (no NNAPI). NCNN int8 abstracted the image;
        ONNX on VM gave a coherent scene with identical settings.
        Same seed/CFG/DDIM/emb as NCNN path; VAE via existing NCNN CPU. */
    private void generateOnnx() throws Exception {
        String tag = "gen-onnx";
        append("— [" + tag + "] توليد كامل ONNX الأصلي CPU، خطوات=" + selSteps
                + " موجّه=" + PRESET_NAMES[selPreset] + " (tiny-sd، تجريبي) —");
        File f = unetFile();
        if (!f.exists()) {
            append("⛔ unet.onnx الأصلي غير مستورد بعد (~310MB). استورده أولاً بزر الاستيراد.");
            saveReport(tag + "-no-model");
            return;
        }
        append("حجم unet.onnx: " + (f.length() / 1048576) + "MB");
        if (!thermalGuard()) return;
        // embedding fp16 asset -> float[2*77*768]
        byte[] embRaw = readAsset("prompts/p" + selPreset + ".f16");
        float[] emb = new float[2 * 77 * 768];
        for (int i = 0; i < emb.length; i++) {
            int h = (embRaw[i * 2] & 0xff) | ((embRaw[i * 2 + 1] & 0xff) << 8);
            emb[i] = halfToFloat(h);
        }
        // initial latent: exact LCG Box-Muller replica of native path
        int n = 4 * 32 * 48;
        float[] x = new float[n];
        long seed = 111L & 0xffffffffL;
        for (int i = 0; i < n; i += 2) {
            seed = (seed * 1664525L + 1013904223L) & 0xffffffffL;
            float u1 = (float) (((seed >> 8) & 0xffff) / 65536.0 + 1e-6);
            seed = (seed * 1664525L + 1013904223L) & 0xffffffffL;
            float u2 = (float) (((seed >> 8) & 0xffff) / 65536.0 + 1e-6);
            float r = (float) Math.sqrt(-2.0 * Math.log(u1));
            float th = (float) (6.2831853 * u2);
            x[i] = r * (float) Math.cos(th);
            if (i + 1 < n) x[i + 1] = r * (float) Math.sin(th);
        }
        // DDIM alphas_cumprod scaled-linear betas
        double[] ac = new double[1000];
        double prod = 1.0;
        for (int i = 0; i < 1000; i++) {
            double b = Math.pow(Math.sqrt(0.00085)
                    + (Math.sqrt(0.012) - Math.sqrt(0.00085)) * i / 999.0, 2.0);
            prod *= (1.0 - b);
            ac[i] = prod;
        }
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(2);
        stageMark(tag, "before-load");
        long t0 = System.nanoTime();
        OrtSession session = env.createSession(f.getAbsolutePath(), opts);
        append("[" + tag + "] إنشاء جلسة ONNX: "
                + (System.nanoTime() - t0) / 1000000 + "ms");
        stageMark(tag, "after-load");
        int steps = selSteps;
        try {
            for (int i = 0; i < steps; i++) {
                if (!thermalGuard()) return;
                int t = (int) Math.round(999.0 * (steps - 1 - i) / (steps - 1));
                float[] sample = new float[2 * n];
                System.arraycopy(x, 0, sample, 0, n);
                System.arraycopy(x, 0, sample, n, n);
                Map<String, OnnxTensor> tensors = new HashMap<String, OnnxTensor>();
                tensors.put("sample", OnnxTensor.createTensor(env,
                        FloatBuffer.wrap(sample), new long[]{2, 4, 32, 48}));
                tensors.put("timestep", OnnxTensor.createTensor(env,
                        FloatBuffer.wrap(new float[]{(float) t}), new long[]{}));
                tensors.put("encoder_hidden_states", OnnxTensor.createTensor(env,
                        FloatBuffer.wrap(emb), new long[]{2, 77, 768}));
                stageMark(tag, "before-step" + (i + 1));
                long s0 = System.nanoTime();
                OrtSession.Result out = session.run(tensors);
                float[][][][] eps = (float[][][][]) out.get(0).getValue();
                long ms = (System.nanoTime() - s0) / 1000000;
                double a = ac[t];
                double aNext = i + 1 < steps
                        ? ac[(int) Math.round(999.0 * (steps - 2 - i) / (steps - 1))]
                        : 1.0;
                double mean = 0, var = 0;
                for (int c = 0; c < 4; c++)
                    for (int hh = 0; hh < 32; hh++)
                        for (int ww = 0; ww < 48; ww++) {
                            int idx = (c * 32 + hh) * 48 + ww;
                            double e = eps[0][c][hh][ww]
                                    + 7.0 * (eps[1][c][hh][ww] - eps[0][c][hh][ww]);
                            double x0 = (x[idx] - Math.sqrt(1 - a) * e) / Math.sqrt(a);
                            x[idx] = (float) (Math.sqrt(aNext) * x0
                                    + Math.sqrt(1 - aNext) * e);
                            mean += x[idx];
                        }
                mean /= n;
                for (int k = 0; k < n; k++) var += (x[k] - mean) * (x[k] - mean);
                append("[" + tag + "] خطوة " + (i + 1) + "/" + steps + " t=" + t
                        + " " + ms + "ms latent_std="
                        + String.format("%.4f", Math.sqrt(var / n)));
                out.close();
                for (OnnxTensor tn : tensors.values()) tn.close();
                stageMark(tag, "after-step" + (i + 1));
                if (i + 1 < steps) Thread.sleep(3000);
            }
        } finally {
            session.close();
            opts.close();
        }
        append("حُرّرت جلسة ONNX قبل VAE. تهدئة 3 ثوانٍ…");
        Thread.sleep(3000);
        if (!ncnnReady(tag)) return;
        if (!thermalGuard()) return;
        stageMark(tag, "before-vae");
        byte[] rgb = null;
        try {
            ncnnGenSetLatent(x);
            rgb = ncnnVaeDecode(getAssets(), false);
        } catch (Throwable t) { append("خطأ VAE بعد توليد ONNX: " + t); }
        append(safeLastReport());
        stageMark(tag, "after-vae");
        if (rgb != null) showRgb(rgb, "roro-gen-anime-gen-onnx.png");
        stageMark(tag, "done");
    }

    private void benchNcnn() throws Exception {
        append("— قياس NCNN Vulkan (BSD-3) هيكل Adreno —");
        if (!ncnnReady("هيكل NCNN")) return;
        if (!thermalGuard()) return;
        try {
            append(ncnnVulkanBench());
        } catch (Throwable t) {
            append("تعذر تشغيل NCNN Vulkan: " + t + " | load: " + ncnnLoadError);
        }
        append("NNAPI ممنوع على POCO نهائياً — الطريق CPU ثم NCNN Vulkan.");
    }

    /** Real AnimeGAN through NCNN Vulkan. Explicit button only.
        512x512 when >=1500MB free (comparable to CPU ONNX bench),
        else 256x256 labelled as such to protect the node from LMK. */
    private void benchNcnnAnimeGan() throws Exception {
        append("— قياس AnimeGAN الحقيقي عبر NCNN Vulkan (Adreno) —");
        if (!ncnnReady("AnimeGAN NCNN")) return;
        if (!thermalGuard()) return;
        int size = availMemMb() >= 1500 ? 512 : 256;
        if (size == 256) append("ذاكرة متاحة قليلة — دخل 256×256 بدل 512 حمايةً للعقدة (النتيجة لا تُقارن مباشرة بقياس CPU 512).");
        try {
            append(ncnnAnimeGanLoad(getAssets(), size));
            saveReport("ncnn-animegan-load");
            append("إحماء (تجميع شيدرات):");
            append(ncnnAnimeGanRun());
            saveReport("ncnn-animegan-warmup");
            int runs = 1; // POCO pressure rule: one light timed run per press
            for (int i = 0; i < runs; i++) {
                Thread.sleep(3000); // cooldown
                if (!thermalGuard()) break;
                append("قياس " + (i + 1) + "/" + runs + ":");
                append(ncnnAnimeGanRun());
                append(batteryLine());
                saveReport("ncnn-animegan-stage");
            }
        } catch (Throwable t) {
            append("تعذر تشغيل NCNN Vulkan AnimeGAN: " + t + " | load: " + ncnnLoadError);
        } finally {
            try { ncnnAnimeGanRelease(); } catch (Throwable ignored) { }
        }
        append("NNAPI ممنوع على POCO نهائياً — الطريق CPU ثم NCNN Vulkan.");
    }

    private Uri lastDownloadsReportUri;

    /** v1.6.3: report also to Downloads/roro-gen via MediaStore (no
        storage permission on Android 10+), replacing the previous
        latest file, so other on-device tools can read the last stage
        remotely even after a native crash. App-private copy kept too. */
    private void saveReport(String kind) {
        String text = report.toString();
        String name = "roro-gen-latest-report.txt";
        try {
            File out = new File(getExternalFilesDir(null),
                    "roro-gen-" + kind + "-report.txt");
            FileOutputStream fos = new FileOutputStream(out);
            fos.write(text.getBytes("UTF-8"));
            fos.close();
        } catch (Exception ignored) { }
        String dl = "تعذر كتابة تقرير التنزيلات";
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                if (lastDownloadsReportUri != null) {
                    try { getContentResolver().delete(lastDownloadsReportUri, null, null); }
                    catch (Exception ignored) { }
                }
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Downloads.DISPLAY_NAME, name);
                cv.put(MediaStore.Downloads.MIME_TYPE, "text/plain");
                cv.put(MediaStore.Downloads.RELATIVE_PATH,
                        Environment.DIRECTORY_DOWNLOADS + "/roro-gen");
                cv.put(MediaStore.Downloads.IS_PENDING, 1);
                Uri uri = getContentResolver().insert(
                        MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
                if (uri != null) {
                    OutputStream os = getContentResolver().openOutputStream(uri);
                    os.write(text.getBytes("UTF-8"));
                    os.close();
                    cv.clear();
                    cv.put(MediaStore.Downloads.IS_PENDING, 0);
                    getContentResolver().update(uri, cv, null, null);
                    lastDownloadsReportUri = uri;
                    dl = "Downloads/roro-gen/" + name;
                }
            }
        } catch (Exception e) {
            dl = "تعذر كتابة تقرير التنزيلات: " + e.getMessage();
        }
        append("حُفظ التقرير [" + kind + "]: " + dl);
    }
}
