package com.pushkar.navguide

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.PI
import kotlin.math.sqrt

/** Picks sharp pictures that show something new while mapping. */
class KeyframePicker {
    private var kept: PoseSample? = null
    private var previous: PoseSample? = null

    fun want(s: PoseSample): Boolean {
        val before = previous
        previous = s
        if (!s.tracking || before == null || !before.tracking) return false
        val seconds = (s.timeMs - before.timeMs) / 1000.0
        if (seconds <= 0 || angle(s, before) / seconds > MAX_SPIN_DEG_S) return false // motion blur
        val last = kept
        if (last != null && distance(s, last) < MOVE_M && angle(s, last) < TURN_DEG) return false
        kept = s
        return true
    }

    private fun distance(a: PoseSample, b: PoseSample): Double {
        var sum = 0.0
        for (i in 0..2) sum += (a.t[i] - b.t[i]).toDouble().let { it * it }
        return sqrt(sum)
    }

    private fun angle(a: PoseSample, b: PoseSample): Double {
        var dot = 0.0
        for (i in 0..3) dot += (a.q[i] * b.q[i]).toDouble()
        return 2 * acos(abs(dot).coerceAtMost(1.0)) * 180 / PI
    }

    companion object {
        const val MOVE_M = 0.35
        const val TURN_DEG = 15.0
        const val MAX_SPIN_DEG_S = 45.0
    }
}
