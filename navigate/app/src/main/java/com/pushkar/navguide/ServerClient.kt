package com.pushkar.navguide

import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import org.json.JSONArray
import org.json.JSONObject

/** One picture and the camera it was taken with. */
class Shot(
    val jpeg: ByteArray,
    val pose: PoseSample,
    val focal: FloatArray,
    val centre: FloatArray,
    val size: IntArray,
)

/** Blocking calls to the FastAPI server. Never call these on the main thread. */
class ServerClient(baseUrl: String, private val apiKey: String, private val site: String) {
    private val base = baseUrl.trim().trimEnd('/')

    data class Fix(val transform: MapFromSession?, val reason: String)

    fun startMapping() { call("POST", "/start") }

    fun addKeyframe(shot: Shot): Int = JSONObject(upload("/keyframes", shot)).getInt("count")

    fun addDestination(name: String, at: P2) {
        call("POST", "/destinations", JSONObject().put("name", name).put("x", at.x).put("z", at.z))
    }

    fun build() { call("POST", "/build") }

    fun status(): JSONObject = JSONObject(call("GET", "/status"))

    fun destinations(): List<String> {
        val a = JSONArray(call("GET", "/destinations"))
        return (0 until a.length()).map { a.getJSONObject(it).getString("name") }
    }

    fun localize(shot: Shot): Fix {
        val r = JSONObject(upload("/localize", shot))
        if (!r.getBoolean("ok")) return Fix(null, r.getString("reason"))
        val t = r.getJSONArray("t")
        return Fix(MapFromSession(r.getDouble("yaw"), t.getDouble(0), t.getDouble(2)), "")
    }

    /** Empty when there is no safe way. */
    fun route(from: P2, destination: String): List<P2> {
        val body = JSONObject().put("x", from.x).put("z", from.z).put("destination", destination)
        val w = JSONObject(call("POST", "/route", body)).getJSONArray("waypoints")
        return (0 until w.length()).map { P2(w.getJSONArray(it).getDouble(0), w.getJSONArray(it).getDouble(1)) }
    }

    private fun upload(path: String, shot: Shot): String {
        val camera = JSONObject()
            .put("fx", shot.focal[0].toDouble()).put("fy", shot.focal[1].toDouble())
            .put("cx", shot.centre[0].toDouble()).put("cy", shot.centre[1].toDouble())
            .put("width", shot.size[0]).put("height", shot.size[1])
            .put("t", numbers(shot.pose.t)).put("q", numbers(shot.pose.q))
        val line = "navguide-boundary-7d1f"
        val head = "--$line\r\nContent-Disposition: form-data; name=\"camera\"\r\n\r\n$camera\r\n" +
            "--$line\r\nContent-Disposition: form-data; name=\"image\"; filename=\"frame.jpg\"\r\n" +
            "Content-Type: image/jpeg\r\n\r\n"
        val body = head.toByteArray() + shot.jpeg + "\r\n--$line--\r\n".toByteArray()
        return send("POST", path, "multipart/form-data; boundary=$line", body)
    }

    private fun numbers(a: FloatArray) = JSONArray().also { j -> a.forEach { j.put(it.toDouble()) } }

    private fun call(method: String, path: String, json: JSONObject? = null) =
        send(method, path, "application/json", json?.toString()?.toByteArray())

    private fun send(method: String, path: String, type: String, body: ByteArray?): String {
        val c = URL("$base/sites/$site$path").openConnection() as HttpURLConnection
        try {
            c.requestMethod = method
            c.connectTimeout = 4_000
            c.readTimeout = 10_000
            c.setRequestProperty("X-API-Key", apiKey)
            if (method == "POST") {
                val bytes = body ?: ByteArray(0)
                c.doOutput = true
                c.setRequestProperty("Content-Type", type)
                c.setFixedLengthStreamingMode(bytes.size)
                c.outputStream.use { it.write(bytes) }
            }
            if (c.responseCode !in 200..299) {
                val text = c.errorStream?.use { it.readBytes().decodeToString() }.orEmpty()
                throw IOException("Server said ${c.responseCode}: ${text.take(200)}")
            }
            return c.inputStream.use { it.readBytes().decodeToString() }
        } finally {
            c.disconnect()
        }
    }
}
