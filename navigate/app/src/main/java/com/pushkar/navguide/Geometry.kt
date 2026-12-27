package com.pushkar.navguide

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/** A point or direction on the floor. ARCore axes: x and z are horizontal, y is up. Metres. */
data class P2(val x: Double, val z: Double) {
    operator fun plus(o: P2) = P2(x + o.x, z + o.z)
    operator fun minus(o: P2) = P2(x - o.x, z - o.z)
    operator fun times(k: Double) = P2(x * k, z * k)
    val length get() = hypot(x, z)
}

fun wrap(a: Double): Double = atan2(sin(a), cos(a))

/** Degrees to turn from [from] to [to]; positive is left, negative is right. */
fun turnDegrees(from: P2, to: P2): Double =
    atan2(from.z * to.x - from.x * to.z, from.x * to.x + from.z * to.z) * 180 / PI

/** Moves ARCore session coordinates into map coordinates: a turn about "up", then a shift. */
data class MapFromSession(val yaw: Double, val tx: Double, val tz: Double) {
    fun direction(d: P2) = P2(cos(yaw) * d.x + sin(yaw) * d.z, -sin(yaw) * d.x + cos(yaw) * d.z)
    fun point(p: P2) = direction(p) + P2(tx, tz)
}

/** What ARCore said about one camera frame. */
class PoseSample(
    val tracking: Boolean,
    val timeMs: Long,
    val t: FloatArray,       // position
    val q: FloatArray,       // rotation x, y, z, w
    val forward: FloatArray, // where the camera looks
) {
    val floor get() = P2(t[0].toDouble(), t[2].toDouble())

    /** Horizontal viewing direction, or null when the phone points too far up or down. */
    val heading: P2?
        get() {
            val f = P2(forward[0].toDouble(), forward[2].toDouble())
            return if (f.length < 0.4) null else f * (1 / f.length)
        }
}
