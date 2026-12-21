package org.roro.merge.runtime;

import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.PorterDuff;
import android.graphics.PorterDuffXfermode;
import android.opengl.GLES30;
import android.opengl.GLUtils;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.roro.merge.runtime.MiniJson;

/** GLES3 sprite engine for scene v106 (Anna vs Visitor, 9.5s, 720x1280).
 *
 *  Faithful port of the VM renderer equations (anna_visitor_duel.py +
 *  drawn_parts.py draw_pose88 + visitor mirrored maths + cabbit_duel
 *  background/orbs + particles_fx + edit_techniques impact FX):
 *   - pivot quads, angle 0 = segment down (+y), positive toward -x,
 *     seg_end = (x-sin(a)*L*sc, y+cos(a)*L*sc)
 *   - torso/head/braids at sc = height/src_height, local pivot =
 *     pivot_src-origin_src, squash on torso, sqrt(2-s) head comp.,
 *     braid lag sin(t*2.1-0.8)*3
 *   - limbs at sc/0.6 with pivot_px; shoulder via torso affine
 *     (lean+squash around waist); upper=lean+arm, forearm=+elbow
 *   - legs two-bone IK to planted feet, knee forward (+x Anna,
 *     -x Visitor), shoe flat
 *   - Visitor mirrored pose maths: lean/xoff/head/arm/elbow negated,
 *     shoulder/hip/foot/part sides swapped, mirror waist x=1460 src,
 *     no flipped pixels; torso cleanup alpha=0 rects from scene.json
 *   - z_order from scene.json, expr/hand swap at u>0.5, smoothstep
 *   - Bevouliin parallax + dusk grade, fireflies/sakura particles
 *     with the scene seeds (Python MT19937 replicated so particle
 *     parameters match the VM renderer), orbs/shields/dash ghosts,
 *     sunset-duel grade approximation, impact-frames/yutapon/
 *     velocity-shake on the five beats.
 *  No text on the fight scene; faces visible; feet planted.
 *  Silent: audio is a later step (music/SFX assets are bundled and
 *  hash-verified but not muxed in this version). */
public final class SpriteSceneRenderer {
    public static final int W = 720, H = 1280, FPS = 30;
    public static final double DURATION_S = 9.5;
    public static final int TOTAL_FRAMES = 285;
    private static final String ROOT = "scene106/";

    private final AssetManager assets;
    private Map<String, Object> scene;
    private final Map<String, Tex> textures = new HashMap<>();
    private CharSpec anna, visitor;
    private List<double[]> annaXTrack, visitorXTrack;
    private List<Object[]> annaKeys, visitorKeys; // [time, poseName]
    private double[] beats = new double[0];
    private List<Map<String, Object>> bgLayers = new ArrayList<>();
    private List<Map<String, Object>> orbSpecs = new ArrayList<>();
    private final List<Particle> fireflies = new ArrayList<>();
    private final List<Particle> sakura = new ArrayList<>();
    private Map<String, Object> fireflyCfg, sakuraCfg;
    private double compStrength = 0.32;
    private Map<String, Object> compParams = new LinkedHashMap<>();

    private int spriteProgram, postProgram, vbo, fbo, fboTex;
    private boolean prepared;
    private String provider = "adreno-gles3";
    private int verifiedCount = -1;

    // ------------------------------------------------------------ types
    private static final class Tex { int id, w, h; }
    private static final class Part {
        String file; double ox, oy, px, py; // origin/pivot src
        double pivotPxX, pivotPxY; boolean limb;
        List<double[]> cleanup = new ArrayList<>();
    }
    private static final class Pose {
        double lean, crouch, jump, xoff, sqx = 1, sqy = 1;
        double armL, armR, elbowL, elbowR, head, braid, smear, orb;
        double footL, footR;
        String expr = "Duty_Smile", handL = "openHand", handR = "openHand";
    }
    private static final class CharSpec {
        String name; boolean mirror;
        double srcHeight, waistX, waistY, groundOffset;
        String strikeArm;
        Map<String, double[]> shoulders = new HashMap<>();
        Map<String, double[]> hips = new HashMap<>();
        double upperLen, foreLen, thighLen, shinLen, handTip, bake = 0.6;
        Part torso;
        Map<String, Part> braids = new LinkedHashMap<>();
        Map<String, Part> heads = new LinkedHashMap<>();
        Map<String, Part> limbs = new LinkedHashMap<>();
        List<String> zOrder = new ArrayList<>();
        Map<String, Pose> poses = new LinkedHashMap<>();
    }
    private static final class Particle {
        double ph, life, size, speed, ang0, swayPh, spin, x0, y0;
        String sprite; double[] colour;
    }
    private static final class ArmState {
        double[] shoulder, elbow, wrist, tip;
        double ua, fa, arm, elbowAng;
        String side, handKind;
    }
    private static final class LegState {
        double[] hip, knee, ankle;
        double thighAng, shinAng;
        String side, shoePart;
    }
    private static final class Skeleton {
        Pose pose; double cx, sc, leanEff, alphaMul, t;
        double[] waist;
        Map<String, ArmState> arms = new HashMap<>();
        Map<String, LegState> legs = new HashMap<>();
        double[] headDst; double headAng;
        Map<String, double[]> braidDst = new HashMap<>();
        double[] strikeTip;
    }

    public SpriteSceneRenderer(AssetManager assets) { this.assets = assets; }
    public String provider() { return provider; }
    public int verifiedCount() { return verifiedCount; }

    // ------------------------------------------------- asset loading
    private byte[] readAssetBytes(String path) throws Exception {
        try (InputStream in = assets.open(path);
             ByteArrayOutputStream bos = new ByteArrayOutputStream()) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return bos.toByteArray();
        }
    }

    private static String assetPathFor(String residentPath) {
        String rel = residentPath;
        String[] prefixes = {"roro-motion/resident-v103/",
                "roro-motion/resident-v106/"};
        for (String p : prefixes)
            if (rel.startsWith(p)) rel = rel.substring(p.length());
        return ROOT + rel;
    }

    /** Parse scene.json and verify sha256 of all 49 manifest assets
     *  inside the APK before any rendering. Returns verified count. */
    public int verifyAssets() throws Exception {
        scene = MiniJson.parseObject(
                new String(readAssetBytes(ROOT + "scene.json"), "UTF-8"));
        Map<String, Object> manifest = MiniJson.parseObject(
                new String(readAssetBytes(ROOT + "manifest.json"), "UTF-8"));
        List<Object> entries = MiniJson.arr(manifest, "entries");
        int ok = 0;
        for (Object eo : entries) {
            @SuppressWarnings("unchecked")
            Map<String, Object> e = (Map<String, Object>) eo;
            String path = assetPathFor(MiniJson.str(e, "resident_path", ""));
            byte[] data = readAssetBytes(path);
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            StringBuilder sb = new StringBuilder();
            for (byte b : md.digest(data)) sb.append(String.format("%02x", b));
            if (!sb.toString().equals(MiniJson.str(e, "sha256", ""))
                    || data.length != (long) MiniJson.num(e, "bytes", -1))
                throw new IllegalStateException(
                        "بصمة أصل غير مطابقة: " + path);
            ok++;
        }
        verifiedCount = ok;
        parseScene();
        return ok;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asObj(Object o) {
        return o instanceof Map ? (Map<String, Object>) o
                : new LinkedHashMap<>();
    }
    @SuppressWarnings("unchecked")
    private static List<Object> asArr(Object o) {
        return o instanceof List ? (List<Object>) o : new ArrayList<>();
    }
    private static double[] pair(Object o) {
        List<Object> a = asArr(o);
        if (a.size() < 2) return new double[]{0, 0};
        return new double[]{((Number) a.get(0)).doubleValue(),
                ((Number) a.get(1)).doubleValue()};
    }
    private static double num(Map<String, Object> m, String k, double d) {
        return MiniJson.num(m, k, d);
    }

    private Part parsePart(Map<String, Object> m, boolean limb) {
        Part p = new Part();
        p.file = MiniJson.str(m, "file", "");
        p.limb = limb;
        double[] o = pair(m.get("origin_src"));
        double[] pv = pair(m.get("pivot_src"));
        p.ox = o[0]; p.oy = o[1]; p.px = pv[0]; p.py = pv[1];
        double[] pp = pair(m.get("pivot_px"));
        p.pivotPxX = pp[0]; p.pivotPxY = pp[1];
        for (Object r : asArr(m.get("cleanup_alpha0_rects_px"))) {
            List<Object> a = asArr(r);
            if (a.size() >= 4)
                p.cleanup.add(new double[]{
                        ((Number) a.get(0)).doubleValue(),
                        ((Number) a.get(1)).doubleValue(),
                        ((Number) a.get(2)).doubleValue(),
                        ((Number) a.get(3)).doubleValue()});
        }
        return p;
    }

    private Pose parsePose(Map<String, Object> m) {
        Pose p = new Pose();
        p.lean = num(m, "lean", 0); p.crouch = num(m, "crouch", 0);
        p.jump = num(m, "jump", 0); p.xoff = num(m, "xoff", 0);
        double[] sq = pair(m.get("squash"));
        if (m.containsKey("squash")) { p.sqx = sq[0]; p.sqy = sq[1]; }
        p.armL = num(m, "armL", 0); p.armR = num(m, "armR", 0);
        p.elbowL = num(m, "elbowL", 0); p.elbowR = num(m, "elbowR", 0);
        p.head = num(m, "head", 0); p.braid = num(m, "braid", 0);
        p.smear = num(m, "smear", 0); p.orb = num(m, "orb", 0);
        p.footL = num(m, "footL", 0); p.footR = num(m, "footR", 0);
        p.expr = MiniJson.str(m, "expr", "Duty_Smile");
        p.handL = MiniJson.str(m, "handL", "openHand");
        p.handR = MiniJson.str(m, "handR", "openHand");
        return p;
    }

    private CharSpec parseChar(String name, boolean mirror) {
        Map<String, Object> c = asObj(asObj(scene.get("characters")).get(name));
        CharSpec s = new CharSpec();
        s.name = name; s.mirror = mirror;
        s.srcHeight = num(c, "src_height", 2426);
        double[] waist = pair(c.get("waist_src"));
        s.waistX = waist[0]; s.waistY = waist[1];
        s.groundOffset = num(c, "ground_offset_src", 0);
        s.strikeArm = MiniJson.str(c, "strike_arm", "L");
        s.bake = num(c, "bake_scale_limbs", 0.6);
        for (Map.Entry<String, Object> e
                : asObj(c.get("shoulders_src")).entrySet())
            s.shoulders.put(e.getKey(), pair(e.getValue()));
        for (Map.Entry<String, Object> e : asObj(c.get("hips_src")).entrySet())
            s.hips.put(e.getKey(), pair(e.getValue()));
        Map<String, Object> seg = asObj(c.get("segments_src"));
        s.upperLen = num(seg, "upperArm", 430);
        s.foreLen = num(seg, "forearm", 400);
        s.thighLen = num(seg, "thigh", 730);
        s.shinLen = num(seg, "shin", 730);
        s.handTip = num(seg, "hand_tip", 150);
        s.torso = parsePart(asObj(c.get("torso")), false);
        for (Map.Entry<String, Object> e : asObj(c.get("braids")).entrySet())
            s.braids.put(e.getKey(), parsePart(asObj(e.getValue()), false));
        for (Map.Entry<String, Object> e : asObj(c.get("heads")).entrySet())
            s.heads.put(e.getKey(), parsePart(asObj(e.getValue()), false));
        for (Map.Entry<String, Object> e : asObj(c.get("limbs")).entrySet())
            s.limbs.put(e.getKey(), parsePart(asObj(e.getValue()), true));
        for (Object z : asArr(c.get("z_order"))) s.zOrder.add(String.valueOf(z));
        for (Map.Entry<String, Object> e : asObj(c.get("poses")).entrySet())
            s.poses.put(e.getKey(), parsePose(asObj(e.getValue())));
        return s;
    }

    private List<double[]> parseTrack(List<Object> a) {
        List<double[]> out = new ArrayList<>();
        for (Object o : a) out.add(pair(o));
        return out;
    }
    private List<Object[]> parseKeys(List<Object> a) {
        List<Object[]> out = new ArrayList<>();
        for (Object o : a) {
            List<Object> e = asArr(o);
            out.add(new Object[]{((Number) e.get(0)).doubleValue(),
                    String.valueOf(e.get(1))});
        }
        return out;
    }

    private void parseScene() {
        anna = parseChar("anna", false);
        visitor = parseChar("visitor", true);
        Map<String, Object> tracks = asObj(scene.get("tracks"));
        annaKeys = parseKeys(asArr(tracks.get("anna_pose_keys")));
        visitorKeys = parseKeys(asArr(tracks.get("visitor_pose_keys")));
        annaXTrack = parseTrack(asArr(tracks.get("anna_x_frac")));
        visitorXTrack = parseTrack(asArr(tracks.get("visitor_x_frac")));
        List<Object> b = asArr(scene.get("beats_s"));
        beats = new double[b.size()];
        for (int i = 0; i < b.size(); i++)
            beats[i] = ((Number) b.get(i)).doubleValue();
        bgLayers.clear();
        for (Object o : asArr(asObj(scene.get("background"))
                .get("layers_back_to_front"))) bgLayers.add(asObj(o));
        orbSpecs.clear();
        for (Object o : asArr(asObj(scene.get("effects")).get("orbs")))
            orbSpecs.add(asObj(o));
        Map<String, Object> comp = asObj(scene.get("compositing"));
        compStrength = num(comp, "strength", 0.32);
        compParams = asObj(comp.get("params"));
        for (Object o : asArr(scene.get("particles"))) {
            Map<String, Object> cfg = asObj(o);
            if ("fireflies".equals(MiniJson.str(cfg, "preset", "")))
                fireflyCfg = cfg;
            else if ("sakura".equals(MiniJson.str(cfg, "preset", "")))
                sakuraCfg = cfg;
        }
        buildParticles(fireflyCfg, true, fireflies);
        buildParticles(sakuraCfg, false, sakura);
    }

    /** Replicates particles_fx._particles parameter draws exactly
     *  (Python random.Random(seed) MT19937 + same draw order). */
    private void buildParticles(Map<String, Object> cfg, boolean drift,
            List<Particle> out) {
        out.clear();
        if (cfg == null) return;
        PyRandom r = new PyRandom((long) num(cfg, "seed", 69));
        int count = (int) num(cfg, "count", 0);
        double lifeCfg = num(cfg, "life_s", 7);
        List<Object> sprites = asArr(cfg.get("sprites"));
        List<Object> colours = asArr(cfg.get("colours_rgb"));
        double[] size = pair(cfg.get("size_px"));
        double[] speed = pair(cfg.get("speed"));
        double spinCfg = num(cfg, "spin", 0);
        for (int i = 0; i < count; i++) {
            Particle p = new Particle();
            p.ph = r.uniform(0, 1);
            p.life = lifeCfg * r.uniform(0.65, 1.25);
            p.sprite = String.valueOf(sprites.get(r.choiceIndex(sprites.size())));
            List<Object> col = asArr(colours.get(r.choiceIndex(colours.size())));
            p.colour = new double[]{((Number) col.get(0)).doubleValue() / 255.0,
                    ((Number) col.get(1)).doubleValue() / 255.0,
                    ((Number) col.get(2)).doubleValue() / 255.0};
            p.size = r.uniform(size[0], size[1]);
            p.speed = r.uniform(speed[0], speed[1]);
            p.ang0 = r.uniform(0, 6.283);
            p.swayPh = r.uniform(0, 6.283);
            p.spin = spinCfg * r.uniform(-1, 1);
            if (drift) { p.x0 = r.uniform(0, 1); p.y0 = r.uniform(0, 1); }
            else { p.x0 = r.uniform(-0.05, 1.05); p.y0 = r.uniform(-1, 1); }
            out.add(p);
        }
    }

    // ------------------------------------------------------ GL setup
    private static final String VERT =
        "#version 300 es\n"
        + "layout(location=0) in vec2 aPos;\n"
        + "layout(location=1) in vec2 aUv;\n"
        + "out vec2 vUv; out vec2 vPos;\n"
        + "void main(){ vUv=aUv; vPos=aPos; gl_Position=vec4(aPos,0.0,1.0); }\n";
    private static final String SPRITE_FRAG =
        "#version 300 es\nprecision highp float;\n"
        + "uniform sampler2D tex;\n"
        + "uniform vec4 uTint; uniform float uUseTex;\n"
        + "uniform float uAlphaMode; uniform float uGrade;\n"
        + "in vec2 vUv; in vec2 vPos; out vec4 fragColor;\n"
        + "void main(){\n"
        + " vec4 c;\n"
        + " if(uUseTex>0.5){ vec4 t=texture(tex,vUv);\n"
        + "   if(uAlphaMode>0.5){ float a=pow(clamp(t.r*1.15,0.0,1.0),0.55)*uTint.a;\n"
        + "     c=vec4(uTint.rgb*a,a); }\n"
        + "   else c=vec4(t.rgb*uTint.rgb*uTint.a,t.a*uTint.a);\n"
        + " } else c=vec4(uTint.rgb*uTint.a,uTint.a);\n"
        + " if(uGrade>0.5){ float gy=(1.0-vPos.y)*0.5;\n"
        + "   c.rgb*=vec3(1.06,0.88,0.78)*mix(0.72,1.0,gy); }\n"
        + " fragColor=c; }\n";
    private static final String POST_FRAG =
        "#version 300 es\nprecision highp float;\n"
        + "uniform sampler2D tex;\n"
        + "uniform float uTime,uStrength,uFlash,uImpact;\n"
        + "uniform vec4 uShake; uniform vec2 uTexel;\n"
        + "in vec2 vUv; out vec4 fragColor;\n"
        + "vec3 sampleAt(vec2 uv){ return texture(tex,uv).rgb; }\n"
        + "float hash(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }\n"
        + "void main(){\n"
        + " vec2 uv=vUv;\n"
        + " vec2 c=uv-0.5;\n"
        + " float ca=cos(uShake.z),sa=sin(uShake.z);\n"
        + " c=mat2(ca,-sa,sa,ca)*c/max(uShake.w,0.5);\n"
        + " uv=c+0.5-uShake.xy;\n"
        + " vec2 caOff=(uv-0.5)*0.0036;\n"
        + " vec3 col;\n"
        + " col.r=sampleAt(uv+caOff).r; col.g=sampleAt(uv).g;\n"
        + " col.b=sampleAt(uv-caOff).b;\n"
        + " vec3 blur=vec3(0.0); vec3 hi=vec3(0.0);\n"
        + " for(int i=0;i<12;i++){ float a=float(i)*0.5236;\n"
        + "   vec2 o=vec2(cos(a),sin(a))*uTexel*22.0;\n"
        + "   vec3 s=sampleAt(uv+o); blur+=s;\n"
        + "   float lum=dot(s,vec3(0.299,0.587,0.114));\n"
        + "   hi+=clamp((lum-0.62)/0.38,0.0,1.0)*s; }\n"
        + " blur/=12.0; hi/=12.0;\n"
        + " float radial=length((uv-0.5)*vec2(1.0,1.35));\n"
        + " vec3 f=mix(col,blur,smoothstep(0.55,1.05,radial)*0.30);\n"
        + " f=1.0-(1.0-f)*(1.0-clamp(hi*0.55,0.0,1.0));\n"
        + " float hal=clamp((dot(col,vec3(0.299,0.587,0.114))-0.82)/0.18,0.0,1.0);\n"
        + " f+=hal*0.30*vec3(0.55,0.16,0.05);\n"
        + " f=pow(max(f,0.0),vec3(1.0204,1.0,0.9524))*vec3(1.08,1.0,0.90)\n"
        + "   +vec3(0.02,0.0,-0.01);\n"
        + " f.r*=1.09; f.b*=0.91;\n"
        + " float grey=dot(f,vec3(0.299,0.587,0.114));\n"
        + " f=grey+(f-grey)*1.15;\n"
        + " f=(f-0.5)*1.07+0.5;\n"
        + " f*=1.0-0.34*smoothstep(0.42,1.02,radial);\n"
        + " float grain=(hash(floor(uv/uTexel)+floor(uTime*24.0))-0.5)\n"
        + "   *(2.2/255.0);\n"
        + " f+=grain*clamp(1.0-abs(clamp(f.g,0.0,1.0)-0.5)*1.2,0.25,1.0);\n"
        + " vec3 outc=mix(col,clamp(f,0.0,1.0),uStrength);\n"
        + " if(uFlash>0.003) outc=clamp(outc*(1.0+0.55*uFlash)\n"
        + "   +26.0*uFlash/255.0,0.0,1.0);\n"
        + " if(uImpact>1.5) outc=clamp(outc*1.45-38.0/255.0,0.0,1.0);\n"
        + " else if(uImpact>0.5){ float g=dot(outc,vec3(0.299,0.587,0.114));\n"
        + "   outc=vec3(1.0-step(110.0/255.0,g)); }\n"
        + " else if(uImpact>-0.5) outc=mix(outc,vec3(1.0),0.75);\n"
        + " fragColor=vec4(outc,1.0); }\n";

    /** Compile programs, upload every PNG texture once. EGL current. */
    public void prepare() throws Exception {
        if (scene == null) verifyAssets();
        spriteProgram = buildProgram(SPRITE_FRAG);
        postProgram = buildProgram(POST_FRAG);
        int[] ids = new int[1];
        GLES30.glGenBuffers(1, ids, 0);
        vbo = ids[0];
        // scene FBO (post pass target)
        GLES30.glGenTextures(1, ids, 0);
        fboTex = ids[0];
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTex);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_MIRRORED_REPEAT);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_MIRRORED_REPEAT);
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
                W, H, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null);
        GLES30.glGenFramebuffers(1, ids, 0);
        fbo = ids[0];
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo);
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER,
                GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, fboTex, 0);
        if (GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                != GLES30.GL_FRAMEBUFFER_COMPLETE)
            throw new RuntimeException("scene FBO incomplete");
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);

        // upload all 46 PNGs once (audio stays bundled, silent export)
        Map<String, Object> manifest = MiniJson.parseObject(
                new String(readAssetBytes(ROOT + "manifest.json"), "UTF-8"));
        for (Object eo : MiniJson.arr(manifest, "entries")) {
            Map<String, Object> e = asObj(eo);
            String path = assetPathFor(MiniJson.str(e, "resident_path", ""));
            if (!path.endsWith(".png")) continue;
            String base = path.substring(path.lastIndexOf('/') + 1);
            if (textures.containsKey(base)) continue;
            Bitmap bmp;
            try (InputStream in = assets.open(path)) {
                bmp = BitmapFactory.decodeStream(in);
            }
            if (bmp == null)
                throw new IllegalStateException("ما انقرأت الصورة " + path);
            if (base.startsWith("layer-")) { // original: fit frame height
                Bitmap scaled = Bitmap.createScaledBitmap(bmp,
                        (int) (bmp.getWidth() * (H / (double) bmp.getHeight())),
                        H, true);
                if (scaled != bmp) { bmp.recycle(); bmp = scaled; }
            } else if (base.equals("light_01.png") || base.equals("flare_01.png")
                    || base.equals("circle_02.png")) {
                Bitmap scaled = Bitmap.createScaledBitmap(bmp, 160, 160, true);
                if (scaled != bmp) { bmp.recycle(); bmp = scaled; }
            } else if (base.equals("visitor-a-torso.png")
                    && visitor != null && !visitor.torso.cleanup.isEmpty()) {
                Bitmap mut = bmp.copy(Bitmap.Config.ARGB_8888, true);
                bmp.recycle(); bmp = mut;
                Canvas canvas = new Canvas(bmp);
                Paint paint = new Paint();
                paint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.CLEAR));
                for (double[] r : visitor.torso.cleanup)
                    canvas.drawRect((float) r[0], (float) r[1],
                            (float) r[2], (float) r[3], paint);
            }
            Tex tex = new Tex();
            tex.w = bmp.getWidth(); tex.h = bmp.getHeight();
            GLES30.glGenTextures(1, ids, 0);
            tex.id = ids[0];
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex.id);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                    GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                    GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                    GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                    GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
            GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0);
            bmp.recycle();
            textures.put(base, tex);
        }
        String renderer = GLES30.glGetString(GLES30.GL_RENDERER);
        String version = GLES30.glGetString(GLES30.GL_VERSION);
        provider = "adreno-gles3 (" + renderer + ", " + version
                + ") + mediacodec";
        prepared = true;
    }

    public void release() {
        if (spriteProgram != 0) GLES30.glDeleteProgram(spriteProgram);
        if (postProgram != 0) GLES30.glDeleteProgram(postProgram);
        int[] texIds = new int[textures.size() + 1];
        int i = 0;
        for (Tex t : textures.values()) texIds[i++] = t.id;
        texIds[i] = fboTex;
        GLES30.glDeleteTextures(texIds.length, texIds, 0);
        textures.clear();
        if (fbo != 0) GLES30.glDeleteFramebuffers(1, new int[]{fbo}, 0);
        if (vbo != 0) GLES30.glDeleteBuffers(1, new int[]{vbo}, 0);
        prepared = false;
    }

    // ---------------------------------------------------- draw utils
    private FloatBuffer buf(float[] data) {
        FloatBuffer b = ByteBuffer.allocateDirect(data.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        b.put(data).position(0);
        return b;
    }

    /** verts: interleaved x,y,u,v in NDC/uv. */
    private void drawVerts(float[] verts, int mode) {
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo);
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, verts.length * 4,
                buf(verts), GLES30.GL_DYNAMIC_DRAW);
        GLES30.glEnableVertexAttribArray(0);
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, 0);
        GLES30.glEnableVertexAttribArray(1);
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, 8);
        GLES30.glDrawArrays(mode, 0, verts.length / 4);
        GLES30.glDisableVertexAttribArray(0);
        GLES30.glDisableVertexAttribArray(1);
    }

    private void setUniforms(Tex tex, double r, double g, double b,
            double a, boolean useTex, boolean lumAlpha, boolean grade,
            boolean additive) {
        GLES30.glUseProgram(spriteProgram);
        if (tex != null) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex.id);
            GLES30.glUniform1i(
                    GLES30.glGetUniformLocation(spriteProgram, "tex"), 0);
        }
        GLES30.glUniform4f(
                GLES30.glGetUniformLocation(spriteProgram, "uTint"),
                (float) r, (float) g, (float) b, (float) a);
        GLES30.glUniform1f(
                GLES30.glGetUniformLocation(spriteProgram, "uUseTex"),
                useTex ? 1f : 0f);
        GLES30.glUniform1f(
                GLES30.glGetUniformLocation(spriteProgram, "uAlphaMode"),
                lumAlpha ? 1f : 0f);
        GLES30.glUniform1f(
                GLES30.glGetUniformLocation(spriteProgram, "uGrade"),
                grade ? 1f : 0f);
        if (additive)
            GLES30.glBlendFunc(GLES30.GL_ONE, GLES30.GL_ONE);
        else
            GLES30.glBlendFunc(GLES30.GL_ONE,
                    GLES30.GL_ONE_MINUS_SRC_ALPHA);
    }

    private static double ndcX(double x) { return x / W * 2 - 1; }
    private static double ndcY(double y) { return 1 - y / H * 2; }

    /** Pivot quad: local tex px, pivot at dst, rotated angleDeg
     *  (0=down, + toward -x), scaled sx/sy screen px per tex px. */
    private void drawQuad(Tex tex, double dstX, double dstY, double angleDeg,
            double sx, double sy, double pivotX, double pivotY,
            double r, double g, double b, double a,
            boolean lumAlpha, boolean additive) {
        double ang = Math.toRadians(angleDeg);
        double cos = Math.cos(ang), sin = Math.sin(ang);
        double[][] corners = {{0, 0}, {tex.w, 0}, {tex.w, tex.h}, {0, tex.h}};
        double[][] uvs = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        float[] verts = new float[6 * 4];
        int[] order = {0, 1, 2, 0, 2, 3};
        for (int i = 0; i < 6; i++) {
            double lx = (corners[order[i]][0] - pivotX) * sx;
            double ly = (corners[order[i]][1] - pivotY) * sy;
            double x = dstX + lx * cos - ly * sin;
            double y = dstY + lx * sin + ly * cos;
            verts[i * 4] = (float) ndcX(x);
            verts[i * 4 + 1] = (float) ndcY(y);
            verts[i * 4 + 2] = (float) uvs[order[i]][0];
            verts[i * 4 + 3] = (float) uvs[order[i]][1];
        }
        setUniforms(tex, r, g, b, a, true, lumAlpha, false, additive);
        drawVerts(verts, GLES30.GL_TRIANGLES);
    }

    private void drawPart(Part part, double dstX, double dstY,
            double angleDeg, double sx, double sy, double alpha) {
        Tex tex = textures.get(part.file);
        if (tex == null) return;
        if (part.limb)
            drawQuad(tex, dstX, dstY, angleDeg, sx, sy,
                    part.pivotPxX, part.pivotPxY, 1, 1, 1, alpha,
                    false, false);
        else
            drawQuad(tex, dstX, dstY, angleDeg, sx, sy,
                    part.px - part.ox, part.py - part.oy, 1, 1, 1, alpha,
                    false, false);
    }

    /** Solid-colour screen-space polygon (triangle fan points). */
    private void drawPoly(List<double[]> pts, double r, double g, double b,
            double a, boolean additive) {
        if (pts.size() < 3) return;
        float[] verts = new float[(pts.size() - 2) * 3 * 4];
        int v = 0;
        for (int i = 1; i + 1 < pts.size(); i++) {
            int[] idx = {0, i, i + 1};
            for (int k : idx) {
                verts[v++] = (float) ndcX(pts.get(k)[0]);
                verts[v++] = (float) ndcY(pts.get(k)[1]);
                verts[v++] = 0; verts[v++] = 0;
            }
        }
        setUniforms(null, r, g, b, a, false, false, false, additive);
        drawVerts(verts, GLES30.GL_TRIANGLES);
    }

    private void drawEllipse(double cx, double cy, double rx, double ry,
            double r, double g, double b, double a) {
        List<double[]> pts = new ArrayList<>();
        for (int i = 0; i < 40; i++) {
            double ang = i / 40.0 * Math.PI * 2;
            pts.add(new double[]{cx + rx * Math.cos(ang),
                    cy + ry * Math.sin(ang)});
        }
        drawPoly(pts, r, g, b, a, false);
    }

    /** Ellipse arc ribbon, angles in degrees like cv2.ellipse. */
    private void drawArc(double cx, double cy, double rx, double ry,
            double rotDeg, double startDeg, double endDeg, double width,
            double r, double g, double b, double a) {
        double rot = Math.toRadians(rotDeg);
        double cosR = Math.cos(rot), sinR = Math.sin(rot);
        int steps = Math.max(8, (int) Math.abs(endDeg - startDeg) / 4);
        List<double[]> strip = new ArrayList<>();
        for (int i = 0; i <= steps; i++) {
            double ang = Math.toRadians(
                    startDeg + (endDeg - startDeg) * i / steps);
            double ex = rx * Math.cos(ang), ey = ry * Math.sin(ang);
            double len = Math.max(1e-6, Math.hypot(ex, ey));
            double nx = ex / len, ny = ey / len;
            double ox = ex + nx * width / 2, oy = ey + ny * width / 2;
            double ix = ex - nx * width / 2, iy = ey - ny * width / 2;
            strip.add(new double[]{cx + ox * cosR - oy * sinR,
                    cy + ox * sinR + oy * cosR});
            strip.add(new double[]{cx + ix * cosR - iy * sinR,
                    cy + ix * sinR + iy * cosR});
        }
        float[] verts = new float[strip.size() * 4];
        for (int i = 0; i < strip.size(); i++) {
            verts[i * 4] = (float) ndcX(strip.get(i)[0]);
            verts[i * 4 + 1] = (float) ndcY(strip.get(i)[1]);
            verts[i * 4 + 2] = 0; verts[i * 4 + 3] = 0;
        }
        setUniforms(null, r, g, b, a, false, false, false, false);
        drawVerts(verts, GLES30.GL_TRIANGLE_STRIP);
    }

    private void drawLine(double x0, double y0, double x1, double y1,
            double width, double r, double g, double b, double a) {
        double dx = x1 - x0, dy = y1 - y0;
        double len = Math.max(1e-6, Math.hypot(dx, dy));
        double nx = -dy / len * width / 2, ny = dx / len * width / 2;
        List<double[]> pts = new ArrayList<>();
        pts.add(new double[]{x0 + nx, y0 + ny});
        pts.add(new double[]{x1 + nx, y1 + ny});
        pts.add(new double[]{x1 - nx, y1 - ny});
        pts.add(new double[]{x0 - nx, y0 - ny});
        drawPoly(pts, r, g, b, a, false);
    }

    // ----------------------------------------------------- animation
    private static double smooth(double a, double b, double x) {
        double u = b > a ? (x - a) / (b - a) : (x >= b ? 1 : 0);
        u = Math.max(0, Math.min(1, u));
        return u * u * (3 - 2 * u);
    }
    private static double ease(double u) {
        u = Math.max(0, Math.min(1, u));
        return u * u * (3 - 2 * u);
    }
    private static double lerp(double a, double b, double e) {
        return a + (b - a) * e;
    }

    private Pose blendPose(Pose a, Pose b, double u) {
        double e = ease(u);
        Pose p = new Pose();
        p.lean = lerp(a.lean, b.lean, e);
        p.crouch = lerp(a.crouch, b.crouch, e);
        p.jump = lerp(a.jump, b.jump, e);
        p.xoff = lerp(a.xoff, b.xoff, e);
        p.sqx = lerp(a.sqx, b.sqx, e);
        p.sqy = lerp(a.sqy, b.sqy, e);
        p.armL = lerp(a.armL, b.armL, e);
        p.armR = lerp(a.armR, b.armR, e);
        p.elbowL = lerp(a.elbowL, b.elbowL, e);
        p.elbowR = lerp(a.elbowR, b.elbowR, e);
        p.head = lerp(a.head, b.head, e);
        p.braid = lerp(a.braid, b.braid, e);
        p.smear = lerp(a.smear, b.smear, e);
        p.orb = lerp(a.orb, b.orb, e);
        p.footL = lerp(a.footL, b.footL, e);
        p.footR = lerp(a.footR, b.footR, e);
        p.expr = u > 0.5 ? b.expr : a.expr;
        p.handL = u > 0.5 ? b.handL : a.handL;
        p.handR = u > 0.5 ? b.handR : a.handR;
        return p;
    }

    private Pose poseAt(CharSpec spec, List<Object[]> keys, double t) {
        if (t <= (Double) keys.get(0)[0])
            return spec.poses.get((String) keys.get(0)[1]);
        for (int i = 0; i + 1 < keys.size(); i++) {
            double t0 = (Double) keys.get(i)[0];
            double t1 = (Double) keys.get(i + 1)[0];
            if (t <= t1)
                return blendPose(spec.poses.get((String) keys.get(i)[1]),
                        spec.poses.get((String) keys.get(i + 1)[1]),
                        (t - t0) / Math.max(t1 - t0, 1e-6));
        }
        return spec.poses.get((String) keys.get(keys.size() - 1)[1]);
    }

    private double trackAt(List<double[]> keys, double t) {
        if (t <= keys.get(0)[0]) return keys.get(0)[1];
        for (int i = 0; i + 1 < keys.size(); i++) {
            if (t <= keys.get(i + 1)[0])
                return lerp(keys.get(i)[1], keys.get(i + 1)[1],
                        smooth(keys.get(i)[0], keys.get(i + 1)[0], t));
        }
        return keys.get(keys.size() - 1)[1];
    }

    private static double[] segEnd(double[] start, double angleDeg,
            double length, double sc) {
        double a = Math.toRadians(angleDeg);
        return new double[]{start[0] - Math.sin(a) * length * sc,
                start[1] + Math.cos(a) * length * sc};
    }

    /** Two-bone IK; kneeForward +1 = knee toward +x (Anna),
     *  -1 = toward -x (Visitor). Returns {thighAng, shinAng}. */
    private static double[] ik(double[] hip, double[] foot, double l1,
            double l2, double sc, int kneeForward) {
        double dx = foot[0] - hip[0], dy = foot[1] - hip[1];
        double d = Math.min(Math.hypot(dx, dy), (l1 + l2) * sc * 0.999);
        d = Math.max(d, 1.0);
        double base = Math.toDegrees(Math.atan2(-dx, dy));
        double cosk = (l1 * l1 + l2 * l2 - (d / sc) * (d / sc))
                / (2 * l1 * l2);
        double kneeBend = 180 - Math.toDegrees(Math.acos(
                Math.max(-1, Math.min(1, cosk))));
        double cosa = (l1 * l1 + (d / sc) * (d / sc) - l2 * l2)
                / (2 * l1 * (d / sc));
        double alpha = Math.toDegrees(Math.acos(
                Math.max(-1, Math.min(1, cosa))));
        if (kneeForward > 0) {
            double thigh = base - alpha;
            return new double[]{thigh, thigh + kneeBend};
        }
        double thigh = base + alpha;
        return new double[]{thigh, thigh - kneeBend};
    }

    private Skeleton buildSkeleton(CharSpec spec, Pose pose, double cxBase,
            double ghostOffset, double t, double alphaMul) {
        Skeleton sk = new Skeleton();
        sk.pose = pose; sk.t = t; sk.alphaMul = alphaMul;
        double ground = H * 0.905, height = H * 0.575;
        double sc = height / spec.srcHeight;
        sk.sc = sc;
        double sign = spec.mirror ? -1 : 1;
        double cx = cxBase + sign * pose.xoff * W + ghostOffset;
        sk.cx = cx;
        double waistY = ground
                - (spec.srcHeight + spec.groundOffset - spec.waistY) * sc
                + pose.crouch * height * 0.16 - pose.jump * height;
        sk.waist = new double[]{cx, waistY};
        sk.leanEff = sign * pose.lean;

        // legs: IK to planted feet (jump lifts feet with body)
        double footY = ground - pose.jump * height;
        for (String side : new String[]{"L", "R"}) {
            double[] hipSrc = spec.hips.get(side);
            double footOff = side.equals("L") ? pose.footL : pose.footR;
            if (spec.mirror) footOff = -footOff;
            LegState leg = new LegState();
            leg.side = side;
            leg.hip = new double[]{
                    sk.waist[0] + sign * (hipSrc[0] - spec.waistX) * sc,
                    sk.waist[1] + (hipSrc[1] - spec.waistY) * sc};
            double[] foot = {cx + footOff * height, footY - 62 * sc};
            double[] angs = ik(leg.hip, foot, spec.thighLen, spec.shinLen,
                    sc, spec.mirror ? -1 : 1);
            leg.thighAng = angs[0]; leg.shinAng = angs[1];
            leg.knee = segEnd(leg.hip, leg.thighAng, spec.thighLen, sc);
            leg.ankle = segEnd(leg.knee, leg.shinAng, spec.shinLen, sc);
            leg.shoePart = spec.mirror
                    ? (footOff < 0 ? "shoeL" : "shoeR") : "shoe" + side;
            sk.legs.put(side, leg);
        }

        // arms: shoulder via torso affine (lean+squash around waist)
        for (String side : new String[]{"L", "R"}) {
            double[] shSrc = spec.shoulders.get(side);
            double srcX = spec.mirror ? 2 * spec.waistX - shSrc[0] : shSrc[0];
            ArmState arm = new ArmState();
            arm.side = side;
            arm.shoulder = torsoPoint(spec, sk, srcX, shSrc[1]);
            arm.arm = side.equals("L") ? pose.armL : pose.armR;
            arm.elbowAng = side.equals("L") ? pose.elbowL : pose.elbowR;
            arm.handKind = side.equals("L") ? pose.handL : pose.handR;
            arm.ua = sk.leanEff + sign * arm.arm;
            arm.fa = arm.ua + sign * arm.elbowAng;
            arm.elbow = segEnd(arm.shoulder, arm.ua, spec.upperLen, sc);
            arm.wrist = segEnd(arm.elbow, arm.fa, spec.foreLen, sc);
            arm.tip = segEnd(arm.wrist, arm.fa, spec.handTip, sc);
            sk.arms.put(side, arm);
            if (side.equals(spec.strikeArm)) sk.strikeTip = arm.tip;
        }

        Part head = spec.heads.get(pose.expr);
        if (head == null) head = spec.heads.values().iterator().next();
        double headSrcX = spec.mirror ? 2 * spec.waistX - head.px : head.px;
        sk.headDst = torsoPoint(spec, sk, headSrcX, head.py);
        sk.headAng = sk.leanEff + sign * pose.head;
        for (Map.Entry<String, Part> e : spec.braids.entrySet())
            sk.braidDst.put(e.getKey(),
                    torsoPoint(spec, sk, e.getValue().px, e.getValue().py));
        return sk;
    }

    /** Point in torso source coords -> screen, through lean+squash
     *  affine around the waist (kp._pt equivalent). */
    private double[] torsoPoint(CharSpec spec, Skeleton sk,
            double srcX, double srcY) {
        double a = Math.toRadians(sk.leanEff);
        double dx = (srcX - spec.waistX) * sk.sc * sk.pose.sqx;
        double dy = (srcY - spec.waistY) * sk.sc * sk.pose.sqy;
        return new double[]{sk.waist[0] + dx * Math.cos(a) - dy * Math.sin(a),
                sk.waist[1] + dx * Math.sin(a) + dy * Math.cos(a)};
    }

    private void drawCharacter(CharSpec spec, Skeleton sk) {
        Pose pose = sk.pose;
        double sc = sk.sc, limbScale = sc / spec.bake;
        double ground = H * 0.905, height = H * 0.575;
        double sign = spec.mirror ? -1 : 1;
        for (String entry : spec.zOrder) {
            if (entry.equals("shadow")) {
                double rx = height * 0.16
                        * Math.max(0.2, 1 - pose.jump * 2.2);
                drawEllipse(sk.cx, ground + 6, rx, height * 0.016,
                        26 / 255.0, 34 / 255.0, 30 / 255.0,
                        0.45 * sk.alphaMul);
            } else if (entry.startsWith("thigh")) {
                LegState leg = sk.legs.get(entry.substring(5));
                drawPart(spec.limbs.get(entry), leg.hip[0], leg.hip[1],
                        leg.thighAng, limbScale, limbScale, sk.alphaMul);
            } else if (entry.startsWith("shin")) {
                LegState leg = sk.legs.get(entry.substring(4));
                drawPart(spec.limbs.get(entry), leg.knee[0], leg.knee[1],
                        leg.shinAng, limbScale, limbScale, sk.alphaMul);
            } else if (entry.startsWith("shoe")) {
                LegState leg = sk.legs.get(entry.substring(4));
                drawPart(spec.limbs.get(leg.shoePart), leg.ankle[0],
                        leg.ankle[1], 0, limbScale, limbScale, sk.alphaMul);
            } else if (entry.equals("torso")) {
                drawPart(spec.torso, sk.waist[0], sk.waist[1], sk.leanEff,
                        sc * pose.sqx, sc * pose.sqy, sk.alphaMul);
            } else if (entry.startsWith("upperArm")) {
                ArmState arm = sk.arms.get(entry.substring(8));
                if (arm.side.equals(spec.strikeArm) && pose.smear > 0.05) {
                    for (int k = 3; k >= 1; k--) {
                        double gAng = sk.leanEff
                                + sign * arm.arm * (1 - 0.16 * k * pose.smear);
                        drawPart(spec.limbs.get(entry), arm.shoulder[0],
                                arm.shoulder[1], gAng, limbScale, limbScale,
                                0.10 * sk.alphaMul);
                        double[] elbG = segEnd(arm.shoulder, gAng,
                                spec.upperLen, sc);
                        drawPart(spec.limbs.get("forearm" + arm.side),
                                elbG[0], elbG[1],
                                arm.ua + sign * arm.elbowAng
                                        * (1 - 0.2 * k * pose.smear),
                                limbScale, limbScale, 0.10 * sk.alphaMul);
                    }
                }
                drawPart(spec.limbs.get(entry), arm.shoulder[0],
                        arm.shoulder[1], arm.ua, limbScale, limbScale,
                        sk.alphaMul);
            } else if (entry.startsWith("forearm")) {
                ArmState arm = sk.arms.get(entry.substring(7));
                drawPart(spec.limbs.get(entry), arm.elbow[0], arm.elbow[1],
                        arm.fa, limbScale, limbScale, sk.alphaMul);
            } else if (entry.startsWith("hand")) {
                ArmState arm = sk.arms.get(entry.substring(4));
                drawPart(spec.limbs.get(arm.handKind + arm.side),
                        arm.wrist[0], arm.wrist[1], arm.fa,
                        limbScale, limbScale, sk.alphaMul);
            } else if (entry.equals("head")) {
                Part head = spec.heads.get(pose.expr);
                if (head == null)
                    head = spec.heads.values().iterator().next();
                drawPart(head, sk.headDst[0], sk.headDst[1], sk.headAng,
                        sc * Math.sqrt(2 - pose.sqx),
                        sc * Math.sqrt(2 - pose.sqy), sk.alphaMul);
            } else if (entry.startsWith("braid")) {
                Part braid = spec.braids.get(entry);
                double[] dst = sk.braidDst.get(entry);
                if (braid != null && dst != null)
                    drawPart(braid, dst[0], dst[1],
                            sk.leanEff + pose.braid
                                    + Math.sin(sk.t * 2.1 - 0.8) * 3,
                            sc * pose.sqx, sc * pose.sqy, sk.alphaMul);
            }
        }
    }

    private void drawBackground(double t) {
        double camX = Math.sin(t * 0.35) * W * 0.04;
        for (int i = 0; i < bgLayers.size(); i++) {
            Map<String, Object> layer = bgLayers.get(i);
            String file = MiniJson.str(layer, "file", "");
            String base = file.substring(file.lastIndexOf('/') + 1);
            Tex tex = textures.get(base);
            if (tex == null) continue;
            double parallax = num(layer, "parallax", 0.25 + 0.35 * i);
            double nw = tex.w * (H / (double) tex.h);
            double off = (nw - W) / 2 + camX * parallax
                    + Math.sin(t * 0.11 + i) * 14 * (i + 1);
            off = Math.max(0, Math.min(nw - W, off));
            double u0 = off / nw, u1 = (off + W) / nw;
            float[] verts = {
                -1, 1, (float) u0, 0,   1, 1, (float) u1, 0,
                1, -1, (float) u1, 1,  -1, 1, (float) u0, 0,
                1, -1, (float) u1, 1,  -1, -1, (float) u0, 1};
            setUniforms(tex, 1, 1, 1, 1, true, false, true, false);
            drawVerts(verts, GLES30.GL_TRIANGLES);
        }
    }

    private void drawOrb(double cx, double cy, double r, double[] colour,
            double t) {
        if (r <= 1) return;
        Tex glow = textures.get("light_01.png");
        if (glow != null)
            drawQuad(glow, cx, cy, 0, r * 4.4 / glow.w, r * 4.4 / glow.h,
                    glow.w / 2.0, glow.h / 2.0,
                    colour[0], colour[1], colour[2], 0.55, true, true);
        drawEllipse(cx, cy, r, r, colour[0], colour[1], colour[2], 1);
        drawEllipse(cx - r * 0.3, cy - r * 0.3,
                Math.max(2, r * 0.38), Math.max(2, r * 0.38), 1, 1, 1, 1);
        for (int k = 0; k < 3; k++) {
            double a0 = Math.toDegrees(t * 2.4 + k * 2.1);
            drawArc(cx, cy, r * 1.7, r * 0.62, -18, a0, a0 + 70, 3,
                    colour[0], colour[1], colour[2], 1);
        }
    }

    private double[] orbColour(int idx, int which) {
        if (idx < orbSpecs.size()) {
            Object c = orbSpecs.get(idx).get("colour_rgb");
            List<Object> a = asArr(c);
            if (!a.isEmpty() && a.get(0) instanceof List) {
                List<Object> cc = asArr(a.get(Math.min(which, a.size() - 1)));
                return new double[]{
                        ((Number) cc.get(0)).doubleValue() / 255.0,
                        ((Number) cc.get(1)).doubleValue() / 255.0,
                        ((Number) cc.get(2)).doubleValue() / 255.0};
            }
            if (a.size() >= 3)
                return new double[]{
                        ((Number) a.get(0)).doubleValue() / 255.0,
                        ((Number) a.get(1)).doubleValue() / 255.0,
                        ((Number) a.get(2)).doubleValue() / 255.0};
        }
        return new double[]{1, 0.7, 0.3};
    }
    private double orbRadius(int idx) {
        if (idx < orbSpecs.size())
            return num(orbSpecs.get(idx), "radius_frac_w", 0.045) * W;
        return 0.045 * W;
    }

    private void drawEffects(double t, double annaX, double visX,
            double[] annaHand, double[] visHand) {
        if (beats.length < 5) return;
        double b0 = beats[0], b1 = beats[1], b2 = beats[2],
                b3 = beats[3], b4 = beats[4];
        // b0 visitor orb -> Anna shield
        if (visHand != null && t > b0 - 0.85 && t < b0) {
            if (t < b0 - 0.28)
                drawOrb(visHand[0], visHand[1],
                        smooth(b0 - 0.85, b0 - 0.28, t) * orbRadius(0),
                        orbColour(0, 0), t);
            else {
                double k = smooth(b0 - 0.28, b0, t);
                drawOrb(lerp(visHand[0], annaX + W * 0.08, k),
                        lerp(visHand[1], H * 0.44, k), orbRadius(0),
                        orbColour(0, 0), t);
            }
        }
        if (t > b0 - 0.05 && t < b0 + 0.55) {
            double k = smooth(b0 - 0.05, b0 + 0.12, t)
                    * (1 - smooth(b0 + 0.38, b0 + 0.55, t));
            drawArc(annaX + W * 0.11, H * 0.47, W * 0.065, H * 0.16,
                    0, -82, 82, Math.max(2, 7 * k),
                    90 / 255.0, 230 / 255.0, 160 / 255.0, 0.35 + 0.65 * k);
        }
        // b1 Anna charge orb + thrust arc
        if (annaHand != null && t > b1 - 0.85 && t < b1 + 0.1)
            drawOrb(annaHand[0], annaHand[1],
                    smooth(b1 - 0.85, b1 - 0.15, t) * orbRadius(1),
                    orbColour(1, 0), t);
        if (annaHand != null && t > b1 - 0.12 && t < b1 + 0.35) {
            double k = Math.max(0, 1 - Math.abs(t - b1) / 0.3);
            drawArc(annaHand[0], annaHand[1], W * 0.14, H * 0.09,
                    -35, -40, 95, Math.max(2, 7 * k),
                    120 / 255.0, 1, 190 / 255.0, 0.35 + 0.65 * k);
        }
        // b2 visitor counter orb over Anna duck
        if (visHand != null && t > b2 - 0.8 && t < b2 + 0.45) {
            if (t < b2 - 0.22)
                drawOrb(visHand[0], visHand[1],
                        smooth(b2 - 0.8, b2 - 0.22, t) * orbRadius(2),
                        orbColour(2, 0), t);
            else {
                double k = smooth(b2 - 0.22, b2 + 0.45, t);
                drawOrb(lerp(visHand[0], W * 0.05, k),
                        lerp(visHand[1], H * 0.30, k), orbRadius(2),
                        orbColour(2, 0), t);
            }
        }
        // b3 Anna final orb -> Visitor shield
        if (annaHand != null && t > b3 - 0.85 && t < b3) {
            if (t < b3 - 0.28)
                drawOrb(annaHand[0], annaHand[1],
                        smooth(b3 - 0.85, b3 - 0.28, t) * orbRadius(3),
                        orbColour(3, 0), t);
            else {
                double k = smooth(b3 - 0.28, b3, t);
                drawOrb(lerp(annaHand[0], visX - W * 0.08, k),
                        lerp(annaHand[1], H * 0.44, k), orbRadius(3),
                        orbColour(3, 0), t);
            }
        }
        if (t > b3 - 0.05 && t < b3 + 0.55) {
            double k = smooth(b3 - 0.05, b3 + 0.12, t)
                    * (1 - smooth(b3 + 0.38, b3 + 0.55, t));
            drawArc(visX - W * 0.11, H * 0.47, W * 0.065, H * 0.16,
                    0, 98, 262, Math.max(2, 7 * k),
                    1, 170 / 255.0, 60 / 255.0, 0.35 + 0.65 * k);
        }
        // b4 final clash
        if (annaHand != null && visHand != null
                && t > b4 - 0.7 && t < b4 + 0.2) {
            double ka = smooth(b4 - 0.7, b4, t);
            drawOrb(annaHand[0] + (W * 0.5 - annaHand[0]) * ka * 0.62,
                    annaHand[1], orbRadius(4), orbColour(4, 0), t);
            drawOrb(visHand[0] + (W * 0.5 - visHand[0]) * ka * 0.62,
                    visHand[1], orbRadius(4), orbColour(4, 1), t);
        }
    }

    private void drawParticles(double t) {
        // fireflies (drift, additive glow sprites)
        if (fireflyCfg != null) {
            double sway = num(fireflyCfg, "sway", 60);
            double alphaCfg = num(fireflyCfg, "alpha", 200);
            for (Particle p : fireflies) {
                double age = ((t / p.life) + p.ph) % 1.0 * p.life;
                double u = age / p.life;
                double x = p.x0 * W + Math.sin(age * 0.7 + p.swayPh) * sway
                        + Math.cos(p.ang0) * p.speed * age * 0.3;
                double y = p.y0 * H
                        + Math.cos(age * 0.55 + p.swayPh * 1.3) * sway * 0.7;
                double fade = Math.sin(u * Math.PI)
                        * (0.55 + 0.45 * Math.sin(t * 5.0 + p.swayPh * 3.0));
                double alpha = alphaCfg
                        * Math.max(0, Math.min(1, fade)) / 255.0;
                if (alpha * 255 < 6 || x < -90 || x > W + 90
                        || y < -90 || y > H + 90) continue;
                Tex tex = textures.get(p.sprite + ".png");
                if (tex == null) continue;
                drawQuad(tex, x, y, 0, p.size / tex.w, p.size / tex.h,
                        tex.w / 2.0, tex.h / 2.0,
                        p.colour[0] * 2, p.colour[1] * 2, p.colour[2] * 2,
                        alpha, true, true);
            }
        }
        // sakura (falling petal diamonds, alpha blend)
        if (sakuraCfg != null) {
            double sway = num(sakuraCfg, "sway", 46);
            double wind = num(sakuraCfg, "wind", 35);
            double gravity = num(sakuraCfg, "gravity", 55);
            double alphaCfg = num(sakuraCfg, "alpha", 215);
            for (Particle p : sakura) {
                double age = ((t / p.life) + p.ph) % 1.0 * p.life;
                double u = age / p.life;
                double travel = p.speed * age
                        + 0.5 * Math.abs(gravity) * age * age * 0.35;
                double y = (p.y0 * H + travel) % (H + 80) - 40;
                double x = p.x0 * W + wind * age * 0.4
                        + Math.sin(age * 1.9 + p.swayPh) * sway;
                double fade = Math.sqrt(Math.sin(
                        Math.min(1.0, u * 1.15) * Math.PI));
                double alpha = alphaCfg
                        * Math.max(0, Math.min(1, fade)) / 255.0;
                if (alpha * 255 < 6 || x < -90 || x > W + 90
                        || y < -90 || y > H + 90) continue;
                double ang = p.spin * age + p.ang0;
                List<double[]> pts = new ArrayList<>();
                for (int k = 0; k < 4; k++) {
                    double rr = p.size * (k % 2 == 0 ? 1 : 0.45);
                    pts.add(new double[]{
                            x + Math.cos(ang + k * 1.57) * rr,
                            y + Math.sin(ang + k * 1.57) * rr});
                }
                drawPoly(pts, p.colour[0], p.colour[1], p.colour[2],
                        alpha, false);
            }
        }
    }

    // edit-fx overlay: yutapon cubes + impact focus lines
    private void drawEditFxOverlay(double t) {
        double cx = W / 2.0, cy = H * 0.46;
        for (int bi = 0; bi < beats.length; bi++) {
            double ts = t - beats[bi];
            if (ts < 0 || ts > 0.85) continue;
            Random rng = new Random(11 + bi * 7);
            double alpha = Math.max(0, 0.92 * (1 - ts / 0.85));
            for (int i = 0; i < 34; i++) {
                double ang = rng.nextDouble() * Math.PI * 2;
                double spd = (0.25 + rng.nextDouble() * 0.7) * W;
                double vx = spd * Math.cos(ang);
                double vy = spd * Math.sin(ang) - 0.35 * H * 0.4;
                double x = cx + vx * ts;
                double y = cy + vy * ts + 0.5 * 1.15 * H * ts * ts;
                double s = (7 + rng.nextDouble() * 23) * (1 - 0.35 * ts);
                double rot = rng.nextDouble() * Math.PI
                        + ts * (2 + rng.nextDouble() * 5);
                int shade = 120 + rng.nextInt(125);
                if (x < -60 || x > W + 60 || y < -60 || y > H + 60) continue;
                double r = shade / 255.0, g = shade / 255.0, b = shade / 255.0;
                if (i % 3 == 0) { r *= 0.55; g *= 0.8; }
                List<double[]> pts = new ArrayList<>();
                for (int k = 0; k < 4; k++) {
                    double a = rot + k * Math.PI / 2;
                    pts.add(new double[]{x + s * Math.cos(a),
                            y + s * Math.sin(a)});
                }
                drawPoly(pts, r, g, b, alpha, false);
                List<double[]> side = new ArrayList<>();
                side.add(pts.get(1)); side.add(pts.get(2));
                side.add(new double[]{pts.get(2)[0] + s * 0.45,
                        pts.get(2)[1] + s * 0.45});
                side.add(new double[]{pts.get(1)[0] + s * 0.45,
                        pts.get(1)[1] + s * 0.45});
                drawPoly(side, r * 0.45, g * 0.45, b * 0.45, alpha, false);
            }
        }
        int phase = -1;
        for (double beat : beats) {
            int ph = (int) Math.round((t - beat) * FPS);
            if (ph >= 0 && ph <= 2) phase = ph;
        }
        if (phase >= 0) {
            Random rng = new Random(3);
            int count = (int) (46 * (phase < 2 ? 1.0 : 0.55));
            for (int i = 0; i < 46; i++) {
                double a = rng.nextDouble() * Math.PI * 2;
                double r0 = (0.16 + rng.nextDouble() * 0.14) * W;
                double r1 = r0 + (0.18 + rng.nextDouble() * 0.24) * W;
                if (i >= count) continue;
                drawLine(cx + r0 * Math.cos(a), cy + r0 * Math.sin(a),
                        cx + r1 * Math.cos(a), cy + r1 * Math.sin(a),
                        Math.max(2, W / 240), 1, 1, 1, 1);
            }
        }
    }

    /** Render one frame at time t (seconds) into the default
     *  framebuffer (MediaCodec input surface). */
    public void renderFrame(double t) {
        if (!prepared) throw new IllegalStateException("prepare() first");
        Pose aPose = poseAt(anna, annaKeys, t);
        Pose vPose = poseAt(visitor, visitorKeys, t);
        double annaX = trackAt(annaXTrack, t) * W;
        double visX = trackAt(visitorXTrack, t) * W;

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo);
        GLES30.glViewport(0, 0, W, H);
        GLES30.glDisable(GLES30.GL_DEPTH_TEST);
        GLES30.glEnable(GLES30.GL_BLEND);
        GLES30.glClearColor(24 / 255f, 30 / 255f, 44 / 255f, 1f);
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);

        drawBackground(t);

        // dash ghosts (whole-character alpha 0.15 copies)
        if (beats.length >= 3) {
            if (t > beats[1] - 0.5 && t < beats[1] + 0.05)
                for (int k = 2; k >= 1; k--)
                    drawCharacter(anna, buildSkeleton(anna, aPose, annaX,
                            -k * W * 0.045, t - k * 0.05, 0.15));
            for (int bi : new int[]{0, 2})
                if (t > beats[bi] - 0.5 && t < beats[bi] + 0.05)
                    for (int k = 2; k >= 1; k--)
                        drawCharacter(visitor, buildSkeleton(visitor, vPose,
                                visX, k * W * 0.045, t - k * 0.05, 0.15));
        }

        Skeleton aSk = buildSkeleton(anna, aPose, annaX, 0, t, 1);
        Skeleton vSk = buildSkeleton(visitor, vPose, visX, 0, t, 1);
        drawCharacter(anna, aSk);
        drawCharacter(visitor, vSk);
        drawEffects(t, annaX, visX, aSk.strikeTip, vSk.strikeTip);
        drawParticles(t);

        // post: sunset-duel grade + velocity shake + impact phase
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        GLES30.glViewport(0, 0, W, H);
        GLES30.glDisable(GLES30.GL_BLEND);
        double amp = 0, flash = 0, zoom = 1;
        for (double beat : beats) {
            double dt = t - beat;
            if (dt >= 0 && dt < 0.55) {
                double decay = Math.exp(-dt * 7.5);
                amp = Math.max(amp, decay);
                flash = Math.max(flash, decay);
                zoom = Math.max(zoom, 1 + 0.10 * decay);
            }
        }
        double dx = amp > 0.01 ? amp * 26 * Math.sin(2 * Math.PI * 3.2 * t) : 0;
        double dy = amp > 0.01
                ? amp * 20 * Math.cos(2 * Math.PI * 2.7 * t + 1.3) : 0;
        double ang = amp > 0.01
                ? Math.toRadians(amp * 2.6 * Math.sin(2 * Math.PI * 1.6 * t))
                : 0;
        int phase = -1;
        for (double beat : beats) {
            int ph = (int) Math.round((t - beat) * FPS);
            if (ph >= 0 && ph <= 2) phase = ph;
        }
        GLES30.glUseProgram(postProgram);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTex);
        GLES30.glUniform1i(GLES30.glGetUniformLocation(postProgram, "tex"), 0);
        GLES30.glUniform1f(GLES30.glGetUniformLocation(postProgram, "uTime"),
                (float) t);
        GLES30.glUniform1f(
                GLES30.glGetUniformLocation(postProgram, "uStrength"),
                (float) compStrength);
        GLES30.glUniform1f(GLES30.glGetUniformLocation(postProgram, "uFlash"),
                (float) (amp > 0.01 && flash > 0.05 ? flash : 0));
        GLES30.glUniform1f(GLES30.glGetUniformLocation(postProgram, "uImpact"),
                phase);
        GLES30.glUniform4f(GLES30.glGetUniformLocation(postProgram, "uShake"),
                (float) (dx / W), (float) (-dy / H), (float) ang,
                (float) zoom);
        GLES30.glUniform2f(GLES30.glGetUniformLocation(postProgram, "uTexel"),
                1f / W, 1f / H);
        float[] quad = {-1, -1, 0, 0, 1, -1, 1, 0, 1, 1, 1, 1,
                -1, -1, 0, 0, 1, 1, 1, 1, -1, 1, 0, 1};
        drawVerts(quad, GLES30.GL_TRIANGLES);

        GLES30.glEnable(GLES30.GL_BLEND);
        drawEditFxOverlay(t);
    }

    // -------------------------------------------------------- shaders
    private int buildProgram(String fragSrc) {
        int vs = compile(GLES30.GL_VERTEX_SHADER, VERT);
        int fs = compile(GLES30.GL_FRAGMENT_SHADER, fragSrc);
        int program = GLES30.glCreateProgram();
        GLES30.glAttachShader(program, vs);
        GLES30.glAttachShader(program, fs);
        GLES30.glLinkProgram(program);
        int[] ok = new int[1];
        GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0)
            throw new RuntimeException("program link failed: "
                    + GLES30.glGetProgramInfoLog(program));
        GLES30.glDeleteShader(vs);
        GLES30.glDeleteShader(fs);
        return program;
    }

    private int compile(int type, String src) {
        int shader = GLES30.glCreateShader(type);
        GLES30.glShaderSource(shader, src);
        GLES30.glCompileShader(shader);
        int[] ok = new int[1];
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0)
            throw new RuntimeException("shader compile failed: "
                    + GLES30.glGetShaderInfoLog(shader));
        return shader;
    }

    /** Python random.Random(seed) compatible MT19937:
     *  init_by_array seeding, random() 53-bit, uniform, choice. */
    static final class PyRandom {
        private final int[] mt = new int[624];
        private int index = 625;

        PyRandom(long seed) {
            long s = Math.abs(seed);
            int[] key = new int[Math.max(1, (64 - Long.numberOfLeadingZeros(s)
                    + 31) / 32)];
            for (int i = 0; i < key.length; i++)
                key[i] = (int) (s >>> (32 * i));
            initByArray(key);
        }

        private void initGenrand(int s) {
            mt[0] = s;
            for (int i = 1; i < 624; i++)
                mt[i] = 1812433253 * (mt[i - 1] ^ (mt[i - 1] >>> 30)) + i;
            index = 624;
        }

        private void initByArray(int[] key) {
            initGenrand(19650218);
            int i = 1, j = 0;
            int k = Math.max(624, key.length);
            for (; k > 0; k--) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >>> 30)) * 1664525))
                        + key[j] + j;
                i++; j++;
                if (i >= 624) { mt[0] = mt[623]; i = 1; }
                if (j >= key.length) j = 0;
            }
            for (k = 623; k > 0; k--) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >>> 30)) * 1566083941))
                        - i;
                i++;
                if (i >= 624) { mt[0] = mt[623]; i = 1; }
            }
            mt[0] = 0x80000000;
            index = 624;
        }

        private int next32() {
            if (index >= 624) {
                for (int i = 0; i < 624; i++) {
                    int y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7fffffff);
                    mt[i] = mt[(i + 397) % 624] ^ (y >>> 1);
                    if ((y & 1) != 0) mt[i] ^= 0x9908b0df;
                }
                index = 0;
            }
            int y = mt[index++];
            y ^= y >>> 11;
            y ^= (y << 7) & 0x9d2c5680;
            y ^= (y << 15) & 0xefc60000;
            y ^= y >>> 18;
            return y;
        }

        double random() {
            int a = next32() >>> 5, b = next32() >>> 6;
            return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
        }

        double uniform(double a, double b) { return a + (b - a) * random(); }

        int choiceIndex(int n) { // Python _randbelow
            int k = 32 - Integer.numberOfLeadingZeros(n);
            int r;
            do { r = next32() >>> (32 - k); } while (r >= n);
            return r;
        }
    }
}
