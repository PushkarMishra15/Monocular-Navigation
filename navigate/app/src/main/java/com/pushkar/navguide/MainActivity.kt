package com.pushkar.navguide

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.text.InputType
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.exceptions.UnavailableException
import java.util.Locale
import java.util.concurrent.Executors

/** Everything except the worker calls runs on the main thread. */
class MainActivity : Activity() {
    private enum class State { IDLE, MAPPING, WAITING, NAVIGATING }

    private var state = State.IDLE
    private var run = 0 // goes up at every start and stop, so late answers can be ignored

    private val worker = Executors.newSingleThreadExecutor()
    private var camera: ArCamera? = null
    private var askedInstall = false
    private lateinit var surface: GLSurfaceView
    private lateinit var voice: TextToSpeech
    private var voiceReady = false

    private lateinit var server: EditText
    private lateinit var key: EditText
    private lateinit var site: EditText
    private lateinit var place: EditText
    private lateinit var info: TextView
    private lateinit var mapButton: Button
    private lateinit var placeButton: Button
    private lateinit var choices: LinearLayout

    private var client: ServerClient? = null
    private var pose: PoseSample? = null

    // Mapping
    private var picker = KeyframePicker()
    private var sent = 0
    private var queued = 0
    private var warnedTracking = false

    // Navigation
    private val alignment = Alignment()
    private var destination = ""
    private var guide: Guide? = null
    private var asking = false
    private var routing = false
    private var routeAfter = 0L
    private var shotAt = 0L
    private var hintAt = 0L

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        voice = TextToSpeech(this) { result ->
            voiceReady = result == TextToSpeech.SUCCESS
            if (voiceReady) voice.setLanguage(Locale.ENGLISH)
        }
        buildScreen()
    }

    // ------------------------------------------------------------------ screen

    private fun buildScreen() {
        val prefs = getPreferences(Context.MODE_PRIVATE)
        surface = GLSurfaceView(this).apply {
            setEGLContextClientVersion(2)
            preserveEGLContextOnPause = true
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        server = field("Server address", prefs.getString("server", "http://192.168.1.10:8000"), InputType.TYPE_TEXT_VARIATION_URI)
        key = field("API key, if the server has one", prefs.getString("key", ""), InputType.TYPE_TEXT_VARIATION_PASSWORD)
        site = field("Site name", prefs.getString("site", "corridor1"), 0)
        place = field("Name of this place", "", InputType.TYPE_TEXT_FLAG_CAP_SENTENCES)
        info = TextView(this).apply { textSize = 18f }
        mapButton = button("Start mapping") { if (state == State.MAPPING) finishMapping() else startMapping() }
        placeButton = button("Save this place") { savePlace() }
        choices = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        val pad = (16 * resources.displayMetrics.density).toInt()
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            addView(info)
            addView(button("Stop") { stop("Stopped.") })
            addView(button("Show places to go") { loadPlaces() })
            addView(choices)
            addView(server); addView(key); addView(site)
            addView(mapButton); addView(place); addView(placeButton)
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            fitsSystemWindows = true
            addView(surface, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
            addView(ScrollView(this@MainActivity).apply { addView(panel) },
                LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1.6f))
        }
        setContentView(root)
        show("Ready. Test with a sighted guide only: this app does not see people or moved objects.")
        refresh()
    }

    private fun field(label: String, value: String?, type: Int) = EditText(this).apply {
        hint = label
        setText(value)
        inputType = InputType.TYPE_CLASS_TEXT or type
        setSingleLine()
    }

    private fun button(label: String, action: () -> Unit) = Button(this).apply {
        text = label
        textSize = 18f
        minHeight = (60 * resources.displayMetrics.density).toInt()
        setOnClickListener { action() }
    }

    private fun refresh() {
        val mapping = state == State.MAPPING
        mapButton.text = if (mapping) "Finish mapping and build" else "Start mapping"
        mapButton.isEnabled = mapping || state == State.IDLE
        place.visibility = if (mapping) View.VISIBLE else View.GONE
        placeButton.visibility = place.visibility
        for (v in listOf(server, key, site)) v.isEnabled = state == State.IDLE
    }

    private fun show(text: String) { info.text = text }

    private fun say(text: String) {
        show(text)
        if (voiceReady) voice.speak(text, TextToSpeech.QUEUE_FLUSH, null, "nav")
    }

    // ------------------------------------------------------------------ plumbing

    /** Runs [job] on the worker, then [done] or [failed] on the main thread if still relevant. */
    private fun <T> background(
        job: () -> T,
        failed: (Exception) -> Unit = { stop("Stop. ${it.message ?: "Server problem"}") },
        done: (T) -> Unit,
    ) {
        val mine = run
        worker.execute {
            try {
                val result = job()
                runOnUiThread { if (mine == run) done(result) }
            } catch (e: Exception) {
                runOnUiThread { if (mine == run) failed(e) }
            }
        }
    }

    private fun connect(): ServerClient {
        getPreferences(Context.MODE_PRIVATE).edit()
            .putString("server", server.text.toString())
            .putString("key", key.text.toString())
            .putString("site", site.text.toString().trim())
            .apply()
        return ServerClient(server.text.toString(), key.text.toString(), site.text.toString().trim())
            .also { client = it }
    }

    private fun enter(next: State) {
        run++
        state = next
        camera?.onNextShot = null
        guide = null
        asking = false
        routing = false
        alignment.reset()
        refresh()
    }

    private fun stop(message: String) {
        enter(State.IDLE)
        say(message)
    }

    private fun handlePose(sample: PoseSample) {
        pose = sample
        when (state) {
            State.MAPPING -> mapStep(sample)
            State.NAVIGATING -> navigateStep(sample)
            else -> Unit
        }
    }

    // ------------------------------------------------------------------ mapping

    private fun startMapping() {
        val c = connect()
        enter(State.WAITING)
        show("Contacting the server")
        background({ c.startMapping() }) {
            picker = KeyframePicker()
            sent = 0
            queued = 0
            warnedTracking = false
            enter(State.MAPPING)
            say("Mapping. Walk slowly, with the phone tilted slightly down. Walk the route both ways.")
        }
    }

    private fun mapStep(sample: PoseSample) {
        if (!sample.tracking) {
            if (!warnedTracking && sent > 0) say("Tracking lost. Stand still and point at something with detail.")
            warnedTracking = true
            return
        }
        warnedTracking = false
        val c = client ?: return
        val cam = camera ?: return
        if (queued >= MAX_QUEUED) {
            if (sample.timeMs - hintAt > 4000) {
                hintAt = sample.timeMs
                say("Stand still. The network is slow.")
            }
            return
        }
        if (cam.onNextShot != null || !picker.want(sample)) return
        val mine = run
        queued++
        cam.onNextShot = { shot -> // already on the worker, so uploads stay in order
            val result = runCatching {
                // One retry: a missing keyframe leaves a hole in the map.
                runCatching { c.addKeyframe(shot) }.getOrElse { c.addKeyframe(shot) }
            }
            runOnUiThread {
                if (mine == run && state == State.MAPPING) {
                    queued--
                    result.onSuccess {
                        sent = it
                        show("Mapping: $sent pictures sent")
                    }.onFailure { stop("Mapping stopped. ${it.message}") }
                }
            }
        }
    }

    private fun savePlace() {
        val name = place.text.toString().trim()
        val here = pose
        val c = client
        if (state != State.MAPPING || c == null) return
        if (name.isEmpty()) return say("Type a name first.")
        if (here == null || !here.tracking) return say("Tracking is lost. Try again in a moment.")
        background({ c.addDestination(name, here.floor) }) {
            place.setText("")
            say("Saved $name.")
        }
    }

    private fun finishMapping() {
        val c = client ?: return
        enter(State.WAITING)
        say("Building the map.")
        // The worker finishes pending uploads first because it runs one job at a time.
        background({ c.build() }) { pollBuild(c) }
    }

    private fun pollBuild(c: ServerClient) {
        background({ c.status() }) { s ->
            when (s.getString("state")) {
                "ready" -> stop("The map is ready. Check it on the server's view page before using it.")
                "failed" -> stop("The map failed. ${s.optString("error")}")
                else -> {
                    show("${s.optString("step")}: ${(s.optDouble("progress", 0.0) * 100).toInt()} percent")
                    val mine = run
                    info.postDelayed({ if (mine == run) pollBuild(c) }, 2000)
                }
            }
        }
    }

    // ------------------------------------------------------------------ navigation

    private fun loadPlaces() {
        if (state != State.IDLE) return
        val c = connect()
        background({ c.destinations() }, { say(it.message ?: "Server problem") }) { names ->
            choices.removeAllViews()
            for (n in names) choices.addView(button("Go to $n") { startNavigation(n) })
            say(if (names.isEmpty()) "No places saved." else "${names.size} places. Choose one.")
        }
    }

    private fun startNavigation(name: String) {
        if (state != State.IDLE) return
        connect()
        enter(State.NAVIGATING)
        destination = name
        shotAt = 0
        hintAt = 0
        say("Finding your position. Stand still and turn slowly.")
    }

    private fun navigateStep(s: PoseSample) {
        if (alignment.onPose(s.tracking, s.floor, s.timeMs) == Alignment.Change.LOST) lost(s.timeMs)
        if (!s.tracking) return
        askPosition(s)

        val map = alignment.current
        if (map == null) {
            if (s.timeMs - hintAt > 8000) {
                if (hintAt != 0L) say("Still finding your position. Do not walk. Turn slowly.")
                hintAt = s.timeMs
            }
            return
        }
        val here = map.point(s.floor)
        val g = guide
        if (g == null) {
            if (!routing && s.timeMs >= routeAfter) askRoute(here)
            return
        }
        val heading = s.heading
        if (heading == null) {
            if (s.timeMs - hintAt > 4000) {
                hintAt = s.timeMs
                say("Stop. Hold the phone upright.")
            }
            return
        }
        when (val r = g.update(here, map.direction(heading), s.timeMs)) {
            is Guide.Result.Say -> say(r.text)
            is Guide.Result.Arrived -> stop(r.text)
            Guide.Result.OffRoute -> {
                guide = null
                say("Stop. Finding a new way.")
            }
            Guide.Result.Quiet -> Unit
        }
    }

    private fun lost(nowMs: Long) {
        guide = null
        hintAt = nowMs
        say("Stop. Position lost. Do not walk. Turn slowly.")
    }

    private fun askPosition(s: PoseSample) {
        val c = client ?: return
        val cam = camera ?: return
        if (asking || s.timeMs - shotAt < 1500) return
        asking = true
        shotAt = s.timeMs
        val mine = run
        cam.onNextShot = { shot ->
            val fix = runCatching { c.localize(shot) }
            runOnUiThread { if (mine == run) onFix(fix.getOrNull(), fix.exceptionOrNull()) }
        }
    }

    private fun onFix(fix: ServerClient.Fix?, error: Throwable?) {
        asking = false
        val now = pose ?: return
        if (error != null) show("Server problem: ${error.message}") // Alignment stops us if it lasts
        val t = fix?.transform ?: return
        when (alignment.onFix(t, now.floor, now.timeMs)) {
            Alignment.Change.LOST -> lost(now.timeMs)
            Alignment.Change.FOUND -> {
                routeAfter = now.timeMs
                say("Position found.")
            }
            Alignment.Change.NONE -> Unit
        }
    }

    private fun askRoute(from: P2) {
        val c = client ?: return
        routing = true
        background({ c.route(from, destination) }) { route ->
            routing = false
            if (route.isEmpty()) stop("Stop. There is no safe way from here.")
            else if (alignment.current != null) guide = Guide(route, destination)
        }
    }

    // ------------------------------------------------------------------ lifecycle

    override fun onResume() {
        super.onResume()
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
            return
        }
        try {
            if (camera == null) {
                val status = ArCoreApk.getInstance().requestInstall(this, !askedInstall)
                if (status == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                    askedInstall = true
                    return
                }
                camera = ArCamera(this, worker) { s -> runOnUiThread { handlePose(s) } }
                surface.setRenderer(camera)
                surface.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
            }
            camera?.session?.resume()
            surface.onResume()
        } catch (e: UnavailableException) {
            say("This phone cannot run ARCore. ${e.message.orEmpty()}")
        } catch (e: com.google.ar.core.exceptions.CameraNotAvailableException) {
            say("The camera is in use by another app.")
        }
    }

    override fun onRequestPermissionsResult(code: Int, permissions: Array<out String>, results: IntArray) {
        if (results.firstOrNull() != PackageManager.PERMISSION_GRANTED) {
            say("This app needs the camera. Allow it in the phone's settings.")
        }
    }

    override fun onPause() {
        super.onPause()
        // ARCore coordinates may shift while paused, so never carry on from an old position.
        if (state == State.NAVIGATING) stop("Stop. Navigation ended.")
        if (state == State.MAPPING) stop("Mapping was interrupted. Start it again.")
        camera?.let {
            surface.onPause()
            it.session.pause()
        }
    }

    override fun onDestroy() {
        run++
        voice.shutdown()
        worker.shutdown()
        camera?.session?.close()
        super.onDestroy()
    }

    private companion object {
        const val MAX_QUEUED = 12
    }
}
