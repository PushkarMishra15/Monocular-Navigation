package com.pushkar.navguide

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

/** Turns a route plus the current position into short spoken instructions. */
class Guide(private val route: List<P2>, private val destination: String) {

    sealed interface Result {
        data class Say(val text: String) : Result
        data class Arrived(val text: String) : Result
        object OffRoute : Result
        object Quiet : Result
    }

    private enum class Mode { NONE, TURN, GO }

    private val along = DoubleArray(route.size) // distance from the start to each corner
    private var progress = 0.0
    private var mode = Mode.NONE
    private var lastText = ""
    private var lastAt = 0L

    init {
        require(route.isNotEmpty())
        for (i in 1 until route.size) along[i] = along[i - 1] + (route[i] - route[i - 1]).length
    }

    fun update(here: P2, heading: P2, nowMs: Long): Result {
        val (off, at) = nearest(here)
        if (off > OFF_ROUTE_M) return Result.OffRoute
        progress = max(progress, at)
        if ((route.last() - here).length < ARRIVE_M && along.last() - progress < 2 * ARRIVE_M) {
            return Result.Arrived("Stop. You have arrived at $destination.")
        }

        val target = pointAt(progress + LOOK_AHEAD_M)
        val turn = turnDegrees(heading, target - here)
        // Different limits for starting and ending a turn, so the voice does not flip-flop
        val limit = if (mode == Mode.TURN) 15.0 else 30.0
        val next = if (abs(turn) > limit) Mode.TURN else Mode.GO

        val text = if (next == Mode.TURN) turnText(turn) else goText(target - here)
        val changed = next != mode || (next == Mode.TURN && text != lastText)
        val waited = nowMs - lastAt
        if (!(changed && waited > 900) && waited < if (next == Mode.TURN) 3500 else 6000) return Result.Quiet
        mode = next
        lastText = text
        lastAt = nowMs
        return Result.Say(text)
    }

    private fun turnText(turn: Double): String {
        val side = if (turn > 0) "left" else "right"
        return when {
            abs(turn) > 135 -> "Stop. Turn around."
            abs(turn) > 60 -> "Stop. Turn $side."
            else -> "Turn slightly $side."
        }
    }

    private fun goText(direction: P2): String {
        // Walk along the route until it bends away from the current direction
        var d = progress + LOOK_AHEAD_M
        var bend = 0.0
        while (d < along.last()) {
            bend = turnDegrees(direction, pointAt(d + 0.5) - pointAt(d))
            if (abs(bend) > 30 && pointAt(d + 0.5) != pointAt(d)) break
            bend = 0.0
            d += 0.25
        }
        val steps = max(1, ((minOf(d, along.last()) - progress) / STEP_M).roundToInt())
        val then = if (bend == 0.0) "" else if (bend > 0) ", then left" else ", then right"
        return "Go straight, $steps ${if (steps == 1) "step" else "steps"}$then."
    }

    /** Distance to the route and how far along it, looking only near the current progress. */
    private fun nearest(p: P2): Pair<Double, Double> {
        if (route.size == 1) return (p - route[0]).length to 0.0
        var best = Double.MAX_VALUE to progress
        for (i in 1 until route.size) {
            if (along[i] < progress - 1 || along[i - 1] > progress + 3) continue
            val a = route[i - 1]
            val ab = route[i] - a
            val len = ab.length
            if (len == 0.0) continue
            val k = (((p - a).x * ab.x + (p - a).z * ab.z) / (len * len)).coerceIn(0.0, 1.0)
            val d = (p - (a + ab * k)).length
            if (d < best.first) best = d to along[i - 1] + k * len
        }
        return best
    }

    private fun pointAt(d: Double): P2 {
        for (i in 1 until route.size) {
            if (d <= along[i] && along[i] > along[i - 1]) {
                val k = ((d - along[i - 1]) / (along[i] - along[i - 1])).coerceAtLeast(0.0)
                return route[i - 1] + (route[i] - route[i - 1]) * k
            }
        }
        return route.last()
    }

    companion object {
        const val LOOK_AHEAD_M = 1.0
        const val OFF_ROUTE_M = 0.9
        const val ARRIVE_M = 0.6
        const val STEP_M = 0.6
    }
}
