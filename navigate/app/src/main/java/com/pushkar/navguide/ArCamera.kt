package com.pushkar.navguide

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.util.Log
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.ExecutorService
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/** Runs ARCore on the GL thread, draws the camera picture, and hands out poses and pictures. */
class ArCamera(
    context: Context,
    private val worker: ExecutorService,
    private val onPose: (PoseSample) -> Unit,
) : GLSurfaceView.Renderer {

    val session = Session(context)

    /** Set this to receive the next picture, on the worker thread. */
    @Volatile var onNextShot: ((Shot) -> Unit)? = null

    private var texture = 0
    private var program = 0
    private var width = 1
    private var height = 1
    private var lastPoseMs = 0L
    private val corners = floats(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    private val uv = floats(0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f)

    init {
        // Largest CPU picture up to Full HD: more pixels give better matching and depth.
        session.getSupportedCameraConfigs(CameraConfigFilter(session))
            .filter { it.imageSize.width <= 1920 }
            .maxByOrNull { it.imageSize.width * it.imageSize.height }
            ?.let { session.cameraConfig = it }
        val config = Config(session)
        config.updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
        config.focusMode = Config.FocusMode.AUTO
        config.planeFindingMode = Config.PlaneFindingMode.DISABLED
        config.lightEstimationMode = Config.LightEstimationMode.DISABLED
        session.configure(config)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        val id = IntArray(1)
        GLES20.glGenTextures(1, id, 0)
        texture = id[0]
        val target = GLES11Ext.GL_TEXTURE_EXTERNAL_OES
        GLES20.glBindTexture(target, texture)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, shader(GLES20.GL_VERTEX_SHADER, VERTEX))
        GLES20.glAttachShader(program, shader(GLES20.GL_FRAGMENT_SHADER, FRAGMENT))
        GLES20.glLinkProgram(program)
        session.setCameraTextureName(texture)
    }

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
        width = w
        height = h
        GLES20.glViewport(0, 0, w, h)
        session.setDisplayGeometry(0, w, h) // the activity is locked to portrait (ROTATION_0)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        val frame = try {
            session.update()
        } catch (e: CameraNotAvailableException) {
            Log.w(TAG, "Camera not available", e)
            return
        } catch (e: com.google.ar.core.exceptions.SessionPausedException) {
            return
        }
        if (frame.timestamp == 0L) return
        draw(frame)

        val sample = sample(frame)
        if (sample.timeMs - lastPoseMs >= 100) {
            lastPoseMs = sample.timeMs
            onPose(sample)
        }
        if (sample.tracking && onNextShot != null) shoot(frame, sample)
    }

    private fun sample(frame: Frame): PoseSample {
        val camera = frame.camera
        val pose = camera.pose // of the physical camera, so it matches acquireCameraImage()
        val back = pose.zAxis
        return PoseSample(
            camera.trackingState == TrackingState.TRACKING,
            frame.timestamp / 1_000_000,
            pose.translation,
            pose.rotationQuaternion,
            floatArrayOf(-back[0], -back[1], -back[2]),
        )
    }

    private fun shoot(frame: Frame, sample: PoseSample) {
        val image = try {
            frame.acquireCameraImage()
        } catch (e: NotYetAvailableException) {
            return // the next frame will do
        } catch (e: RuntimeException) {
            Log.w(TAG, "No camera picture", e)
            return
        }
        val callback = onNextShot
        onNextShot = null
        val lens = frame.camera.imageIntrinsics
        val focal = lens.focalLength
        val centre = lens.principalPoint
        val size = lens.imageDimensions
        val w = image.width
        val h = image.height
        val nv21 = image.use { nv21(it) }
        if (callback == null) return
        worker.execute {
            val out = ByteArrayOutputStream()
            YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), 88, out)
            callback(Shot(out.toByteArray(), sample, focal, centre, size))
        }
    }

    private fun nv21(image: Image): ByteArray {
        val w = image.width
        val h = image.height
        val out = ByteArray(w * h * 3 / 2)
        val y = image.planes[0]
        val row = y.buffer.duplicate()
        for (r in 0 until h) {
            row.position(r * y.rowStride)
            row.get(out, r * w, w)
        }
        val u = image.planes[1]
        val v = image.planes[2]
        var at = w * h
        for (r in 0 until h / 2) {
            for (c in 0 until w / 2) {
                out[at++] = v.buffer.get(r * v.rowStride + c * v.pixelStride)
                out[at++] = u.buffer.get(r * u.rowStride + c * u.pixelStride)
            }
        }
        return out
    }

    private fun draw(frame: Frame) {
        corners.rewind()
        uv.rewind()
        frame.transformCoordinates2d(
            Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, corners,
            Coordinates2d.TEXTURE_NORMALIZED, uv,
        )
        corners.rewind()
        uv.rewind()
        GLES20.glUseProgram(program)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture)
        val p = GLES20.glGetAttribLocation(program, "position")
        val t = GLES20.glGetAttribLocation(program, "coordinate")
        GLES20.glVertexAttribPointer(p, 2, GLES20.GL_FLOAT, false, 0, corners)
        GLES20.glVertexAttribPointer(t, 2, GLES20.GL_FLOAT, false, 0, uv)
        GLES20.glEnableVertexAttribArray(p)
        GLES20.glEnableVertexAttribArray(t)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun shader(type: Int, source: String): Int {
        val id = GLES20.glCreateShader(type)
        GLES20.glShaderSource(id, source)
        GLES20.glCompileShader(id)
        return id
    }

    private fun floats(vararg v: Float): FloatBuffer =
        ByteBuffer.allocateDirect(v.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            put(v)
            rewind()
        }

    private companion object {
        const val TAG = "ArCamera"
        const val VERTEX = """
            attribute vec4 position;
            attribute vec2 coordinate;
            varying vec2 uv;
            void main() { gl_Position = position; uv = coordinate; }
        """
        const val FRAGMENT = """#extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 uv;
            uniform samplerExternalOES picture;
            void main() { gl_FragColor = texture2D(picture, uv); }
        """
    }
}
