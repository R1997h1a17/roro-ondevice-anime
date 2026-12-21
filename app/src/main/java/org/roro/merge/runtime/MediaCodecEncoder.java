package org.roro.merge.runtime;

import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.view.Surface;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;

/** Hardware H.264/HEVC encoder (Snapdragon VPU) fed by a GLES input
 *  Surface — zero-copy from Adreno FBO blit to encoder. Synchronous
 *  drain after each frame; simple and correct for batch jobs.
 *  Original code following the standard Android MediaCodec pattern. */
public final class MediaCodecEncoder {
    public static final class Spec {
        public String mime = MediaFormat.MIMETYPE_VIDEO_AVC; // or HEVC
        public int width = 720, height = 1280, fps = 30;
        public int bitrateBps = 8_000_000;
        public int iFrameIntervalS = 2;
    }

    private final Spec spec;
    private final File outFile;
    private MediaCodec codec;
    private MediaMuxer muxer;
    private Surface inputSurface;
    private int trackIndex = -1;
    private boolean muxerStarted;
    private long framesWritten;

    public MediaCodecEncoder(Spec spec, File outFile) {
        this.spec = spec;
        this.outFile = outFile;
    }

    /** Create codec + input surface. Render into surface() via EGL. */
    public Surface prepare() throws IOException {
        MediaFormat format = MediaFormat.createVideoFormat(
                spec.mime, spec.width, spec.height);
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        format.setInteger(MediaFormat.KEY_BIT_RATE, spec.bitrateBps);
        format.setInteger(MediaFormat.KEY_FRAME_RATE, spec.fps);
        format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL,
                spec.iFrameIntervalS);
        codec = MediaCodec.createEncoderByType(spec.mime);
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        inputSurface = codec.createInputSurface();
        codec.start();
        File parent = outFile.getParentFile();
        if (parent != null) parent.mkdirs();
        muxer = new MediaMuxer(outFile.getAbsolutePath(),
                MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        return inputSurface;
    }

    public Surface surface() { return inputSurface; }

    /** Drain available encoded output. Call after each swapped frame. */
    public void drain(boolean endOfStream) {
        if (endOfStream) codec.signalEndOfInputStream();
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        while (true) {
            int idx = codec.dequeueOutputBuffer(info, endOfStream ? 10_000 : 0);
            if (idx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!endOfStream) return;
                continue;
            }
            if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (muxerStarted)
                    throw new RuntimeException("format changed twice");
                trackIndex = muxer.addTrack(codec.getOutputFormat());
                muxer.start();
                muxerStarted = true;
                continue;
            }
            if (idx < 0) continue;
            ByteBuffer buf = codec.getOutputBuffer(idx);
            if (buf != null && info.size > 0 && muxerStarted
                    && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                buf.position(info.offset);
                buf.limit(info.offset + info.size);
                muxer.writeSampleData(trackIndex, buf, info);
                framesWritten++;
            }
            codec.releaseOutputBuffer(idx, false);
            if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) return;
            if (!endOfStream) return; // one buffer per frame is enough here
        }
    }

    public long framesWritten() { return framesWritten; }

    public void finish() {
        try { drain(true); } catch (Exception ignored) { /* report upstream */ }
        release();
    }

    public void release() {
        if (codec != null) {
            try { codec.stop(); } catch (Exception ignored) {}
            codec.release();
            codec = null;
        }
        if (inputSurface != null) { inputSurface.release(); inputSurface = null; }
        if (muxer != null) {
            if (muxerStarted) {
                try { muxer.stop(); } catch (Exception ignored) {}
            }
            muxer.release();
            muxer = null;
            muxerStarted = false;
        }
    }
}
