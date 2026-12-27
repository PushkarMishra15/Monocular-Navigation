package com.pushkar.navguide

import kotlin.math.PI
import kotlin.math.abs

/**
 * Decides whether we really know where we are.
 *
 * The map is the only thing guiding the person, so a wrong position is worse than none:
 * - two fixes in a row must agree before guidance starts,
 * - one fix that contradicts the current position stops guidance,
 * - guidance also stops when there has been no good fix for a while.
 */
class Alignment {
    var current: MapFromSession? = null
        private set
    private var pending: MapFromSession? = null
    private var pendingAt = 0L
    private var goodAt = 0L
    private var goodPlace = P2(0.0, 0.0)

    enum class Change { NONE, FOUND, LOST }

    fun reset() {
        current = null
        pending = null
    }

    fun onFix(fix: MapFromSession, here: P2, nowMs: Long): Change {
        val now = current
        if (now != null) {
            if (agree(now, fix, here)) {
                accept(fix, here, nowMs)
                return Change.NONE
            }
            current = null
            pending = fix
            pendingAt = nowMs
            return Change.LOST
        }
        val before = pending
        pending = fix
        val confirmed = before != null && nowMs - pendingAt < PENDING_MS && agree(before, fix, here)
        pendingAt = nowMs
        if (!confirmed) return Change.NONE
        accept(fix, here, nowMs)
        return Change.FOUND
    }

    /** Call often, with the newest ARCore position. */
    fun onPose(tracking: Boolean, here: P2, nowMs: Long): Change {
        if (current == null) {
            if (!tracking) pending = null
            return Change.NONE
        }
        val stale = nowMs - goodAt > MAX_AGE_MS || (here - goodPlace).length > MAX_WALK_M
        if (tracking && !stale) return Change.NONE
        reset()
        return Change.LOST
    }

    private fun accept(fix: MapFromSession, here: P2, nowMs: Long) {
        current = fix
        pending = null
        goodAt = nowMs
        goodPlace = here
    }

    private fun agree(a: MapFromSession, b: MapFromSession, here: P2) =
        (a.point(here) - b.point(here)).length < AGREE_M &&
            abs(wrap(a.yaw - b.yaw)) * 180 / PI < AGREE_DEG

    companion object {
        const val AGREE_M = 0.6
        const val AGREE_DEG = 10.0
        const val PENDING_MS = 8_000L
        const val MAX_AGE_MS = 12_000L
        const val MAX_WALK_M = 8.0
    }
}
