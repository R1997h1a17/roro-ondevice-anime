package org.roro.merge.runtime;

import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.opengl.GLES30;
import android.opengl.GLUtils;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** GLES 3.0 shader-FX renderer for Adreno.
 *
 *  Pipeline per frame:
 *    pass 0  transition.frag (gl-transitions contract: fromTex/toTex/
 *            progress/ratio) or a passthrough of fromTex
 *    pass n  comp-*.frag compositing chain, ping-pong FBOs
 *    final   blit to the default framebuffer (MediaCodec input surface)
 *
 *  Special case: bloom-composite reads tex=original frame and
 *  bloomTex=previous pass (bloom-threshold) output.
 *
 *  Resident from/to assets are still images in this version; video
 *  assets (MediaExtractor -> SurfaceTexture) are the merge-time
 *  extension point noted in the README. Original code. */
public final class ShaderFxRenderer {
    private static final String VERT =
        "#version 300 es\n"
        + "layout(location=0) in vec2 aPos;\n"
        + "layout(location=1) in vec2 aUv;\n"
        + "out vec2 vUv;\n"
        + "void main(){ vUv=aUv; gl_Position=vec4(aPos,0.0,1.0); }\n";
    private static final String PASSTHROUGH =
        "#version 300 es\nprecision highp float;\n"
        + "uniform sampler2D tex; in vec2 vUv; out vec4 fragColor;\n"
        + "void main(){ fragColor=texture(tex,vUv); }\n";

    private final int width, height;
    private final List<Integer> programs = new ArrayList<>();
    private final List<String> passNames = new ArrayList<>();
    private int passthroughProgram;
    private int quadVbo;
    private int fromTex, toTex;
    private final int[] fbo = new int[2];
    private final int[] fboTex = new int[2];
    private boolean prepared;

    public ShaderFxRenderer(int width, int height) {
        this.width = width;
        this.height = height;
    }

    /** Compile the pass chain. fragSources[0] may be a transition
     *  shader (has fromTex/toTex) or null for passthrough; the rest are
     *  compositing passes reading "tex". Call with EGL context current. */
    public void prepare(List<String> passNamesIn, List<String> fragSources,
                        Bitmap from, Bitmap to) {
        this.passNames.clear();
        this.passNames.addAll(passNamesIn);
        for (String src : fragSources) programs.add(buildProgram(src));
        passthroughProgram = buildProgram(PASSTHROUGH);
        fromTex = uploadBitmap(from);
        toTex = uploadBitmap(to != null ? to : from);
        setupQuad();
        for (int i = 0; i < 2; i++) {
            int[] ids = new int[1];
            GLES30.glGenTextures(1, ids, 0);
            fboTex[i] = ids[0];
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTex[i]);
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
                    width, height, 0, GLES30.GL_RGBA,
                    GLES30.GL_UNSIGNED_BYTE, null);
            texParams();
            GLES30.glGenFramebuffers(1, ids, 0);
            fbo[i] = ids[0];
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo[i]);
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER,
                    GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D,
                    fboTex[i], 0);
            if (GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                    != GLES30.GL_FRAMEBUFFER_COMPLETE)
                throw new RuntimeException("FBO incomplete");
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        prepared = true;
    }

    /** Render one frame into the default framebuffer (encoder surface).
     *  progress in [0,1]; timeS for grain/animated passes. */
    public void renderFrame(double progress, double timeS,
                            Map<String, Object> params) {
        if (!prepared) throw new IllegalStateException("prepare() first");
        GLES30.glViewport(0, 0, width, height);
        int currentTex = -1;   // output of previous pass
        int originalTex = -1;  // pass-0 output (for bloom-composite)
        int ping = 0;
        if (programs.isEmpty()) {
            drawTo(0, passthroughProgram, fromTex, -1, progress, timeS, params);
            return;
        }
        for (int p = 0; p < programs.size(); p++) {
            boolean last = p == programs.size() - 1;
            int targetFbo = last ? 0 : fbo[ping];
            String name = passNames.get(p);
            if (p == 0 && name.equals("transition.frag")) {
                drawTransition(targetFbo, programs.get(p), progress, params);
            } else if (name.contains("bloom-composite") && originalTex >= 0) {
                drawTo(targetFbo, programs.get(p), originalTex, currentTex,
                        progress, timeS, params);
            } else {
                int input = currentTex >= 0 ? currentTex : fromTex;
                drawTo(targetFbo, programs.get(p), input, -1,
                        progress, timeS, params);
            }
            if (!last) {
                currentTex = fboTex[ping];
                if (p == 0) originalTex = currentTex;
                ping = 1 - ping;
            }
        }
    }

    private void drawTransition(int targetFbo, int program, double progress,
                                Map<String, Object> params) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targetFbo);
        GLES30.glUseProgram(program);
        bindTex(program, "fromTex", 0, fromTex);
        bindTex(program, "toTex", 1, toTex);
        setFloat(program, "progress", (float) progress);
        setFloat(program, "ratio", (float) width / height);
        applyParams(program, params);
        drawQuad();
    }

    private void drawTo(int targetFbo, int program, int tex, int bloomTex,
                        double progress, double timeS,
                        Map<String, Object> params) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targetFbo);
        GLES30.glUseProgram(program);
        bindTex(program, "tex", 0, tex);
        if (bloomTex >= 0) bindTex(program, "bloomTex", 1, bloomTex);
        setFloat(program, "progress", (float) progress);
        setFloat(program, "ratio", (float) width / height);
        setFloat(program, "time", (float) timeS);
        setVec2(program, "texel", 1f / width, 1f / height);
        // Sensible defaults; manifest params override below.
        setFloat(program, "amount", 0.012f);
        setFloat(program, "threshold", 0.72f);
        setFloat(program, "strength", 0.55f);
        applyParams(program, params);
        drawQuad();
    }

    private void applyParams(int program, Map<String, Object> params) {
        if (params == null) return;
        for (Map.Entry<String, Object> e : params.entrySet()) {
            Object v = e.getValue();
            if (v instanceof Number)
                setFloat(program, e.getKey(), ((Number) v).floatValue());
            else if (v instanceof Boolean)
                setFloat(program, e.getKey(), (Boolean) v ? 1f : 0f);
            else if (v instanceof List) {
                List<?> a = (List<?>) v;
                float[] f = new float[a.size()];
                for (int i = 0; i < a.size(); i++)
                    f[i] = a.get(i) instanceof Number
                            ? ((Number) a.get(i)).floatValue() : 0f;
                int loc = GLES30.glGetUniformLocation(program, e.getKey());
                if (loc < 0) continue;
                if (f.length == 2) GLES30.glUniform2f(loc, f[0], f[1]);
                else if (f.length == 3) GLES30.glUniform3f(loc, f[0], f[1], f[2]);
                else if (f.length == 4) GLES30.glUniform4f(loc, f[0], f[1], f[2], f[3]);
                else if (f.length == 1) GLES30.glUniform1f(loc, f[0]);
            }
        }
    }

    private void bindTex(int program, String uniform, int unit, int tex) {
        int loc = GLES30.glGetUniformLocation(program, uniform);
        if (loc < 0) return;
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + unit);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex);
        GLES30.glUniform1i(loc, unit);
    }

    private void setFloat(int program, String name, float v) {
        int loc = GLES30.glGetUniformLocation(program, name);
        if (loc >= 0) GLES30.glUniform1f(loc, v);
    }

    private void setVec2(int program, String name, float x, float y) {
        int loc = GLES30.glGetUniformLocation(program, name);
        if (loc >= 0) GLES30.glUniform2f(loc, x, y);
    }

    private void drawQuad() {
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, quadVbo);
        GLES30.glEnableVertexAttribArray(0);
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, 0);
        GLES30.glEnableVertexAttribArray(1);
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, 8);
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4);
        GLES30.glDisableVertexAttribArray(0);
        GLES30.glDisableVertexAttribArray(1);
    }

    private void setupQuad() {
        // pos.xy, uv.xy — conventional GL orientation; bitmaps are
        // flipped on upload so the encoded frame is upright.
        float[] quad = {
            -1f, -1f, 0f, 0f,
             1f, -1f, 1f, 0f,
            -1f,  1f, 0f, 1f,
             1f,  1f, 1f, 1f,
        };
        FloatBuffer buf = ByteBuffer.allocateDirect(quad.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        buf.put(quad).position(0);
        int[] ids = new int[1];
        GLES30.glGenBuffers(1, ids, 0);
        quadVbo = ids[0];
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, quadVbo);
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, quad.length * 4, buf,
                GLES30.GL_STATIC_DRAW);
    }

    private int uploadBitmap(Bitmap bmp) {
        Matrix flip = new Matrix();
        flip.preScale(1f, -1f);
        Bitmap flipped = Bitmap.createBitmap(bmp, 0, 0,
                bmp.getWidth(), bmp.getHeight(), flip, false);
        int[] ids = new int[1];
        GLES30.glGenTextures(1, ids, 0);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0]);
        texParams();
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, flipped, 0);
        if (flipped != bmp) flipped.recycle();
        return ids[0];
    }

    private void texParams() {
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D,
                GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
    }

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
        if (ok[0] == 0) {
            String log = GLES30.glGetShaderInfoLog(shader);
            GLES30.glDeleteShader(shader);
            throw new RuntimeException("shader compile failed: " + log);
        }
        return shader;
    }

    public void release() {
        for (int p : programs) GLES30.glDeleteProgram(p);
        programs.clear();
        if (passthroughProgram != 0) GLES30.glDeleteProgram(passthroughProgram);
        int[] tex = {fromTex, toTex, fboTex[0], fboTex[1]};
        GLES30.glDeleteTextures(tex.length, tex, 0);
        GLES30.glDeleteFramebuffers(2, fbo, 0);
        GLES30.glDeleteBuffers(1, new int[]{quadVbo}, 0);
        prepared = false;
    }
}
