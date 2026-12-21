package org.roro.merge.runtime;

import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.EGLExt;
import android.view.Surface;

/** Minimal EGL14 offscreen context for Adreno GLES 3.0 rendering into a
 *  MediaCodec input Surface (zero-copy) or a pbuffer for stills.
 *  Original code; standard Android EGL boilerplate pattern. */
public final class EglCore {
    private EGLDisplay display = EGL14.EGL_NO_DISPLAY;
    private EGLContext context = EGL14.EGL_NO_CONTEXT;
    private EGLSurface surface = EGL14.EGL_NO_SURFACE;
    private EGLConfig config;

    public void init(Surface windowSurface, int width, int height) {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        if (display == EGL14.EGL_NO_DISPLAY)
            throw new RuntimeException("eglGetDisplay failed");
        int[] version = new int[2];
        if (!EGL14.eglInitialize(display, version, 0, version, 1))
            throw new RuntimeException("eglInitialize failed");

        int[] attribs = {
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_SURFACE_TYPE,
                windowSurface != null ? EGL14.EGL_WINDOW_BIT : EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE
        };
        EGLConfig[] configs = new EGLConfig[1];
        int[] num = new int[1];
        if (!EGL14.eglChooseConfig(display, attribs, 0, configs, 0, 1, num, 0)
                || num[0] == 0)
            throw new RuntimeException("eglChooseConfig failed (no GLES3 config)");
        config = configs[0];

        int[] ctxAttribs = {EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE};
        context = EGL14.eglCreateContext(display, config,
                EGL14.EGL_NO_CONTEXT, ctxAttribs, 0);
        check("eglCreateContext");

        if (windowSurface != null) {
            int[] surfAttribs = {EGL14.EGL_NONE};
            surface = EGL14.eglCreateWindowSurface(display, config,
                    windowSurface, surfAttribs, 0);
        } else {
            int[] surfAttribs = {
                EGL14.EGL_WIDTH, width, EGL14.EGL_HEIGHT, height,
                EGL14.EGL_NONE
            };
            surface = EGL14.eglCreatePbufferSurface(display, config,
                    surfAttribs, 0);
        }
        check("eglCreateSurface");
        if (!EGL14.eglMakeCurrent(display, surface, surface, context))
            throw new RuntimeException("eglMakeCurrent failed");
    }

    /** Swap with an explicit presentation time (ns) for MediaCodec. */
    public void swap(long presentationTimeNs) {
        EGLExt.eglPresentationTimeANDROID(display, surface, presentationTimeNs);
        if (!EGL14.eglSwapBuffers(display, surface))
            throw new RuntimeException("eglSwapBuffers failed");
    }

    public void release() {
        if (display != EGL14.EGL_NO_DISPLAY) {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE,
                    EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
            if (surface != EGL14.EGL_NO_SURFACE)
                EGL14.eglDestroySurface(display, surface);
            if (context != EGL14.EGL_NO_CONTEXT)
                EGL14.eglDestroyContext(display, context);
            EGL14.eglTerminate(display);
        }
        display = EGL14.EGL_NO_DISPLAY;
        context = EGL14.EGL_NO_CONTEXT;
        surface = EGL14.EGL_NO_SURFACE;
    }

    private void check(String what) {
        int err = EGL14.eglGetError();
        if (err != EGL14.EGL_SUCCESS)
            throw new RuntimeException(what + " EGL error 0x"
                    + Integer.toHexString(err));
    }
}
