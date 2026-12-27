package com.pushkar.navguide

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class LogicTest {
    private val o = P2(0.0, 0.0)
    private val north = P2(0.0, -1.0) // ARCore looks along -z, with +x on the right

    @Test fun leftAndRight() {
        assertEquals(-90.0, turnDegrees(north, P2(1.0, 0.0)), 1e-6)
        assertEquals(90.0, turnDegrees(north, P2(-1.0, 0.0)), 1e-6)
    }

    @Test fun twoAgreeingFixesAreNeeded() {
        val a = Alignment()
        assertEquals(Alignment.Change.NONE, a.onFix(MapFromSession(0.0, 1.0, 1.0), o, 0))
        assertNull(a.current)
        assertEquals(Alignment.Change.NONE, a.onFix(MapFromSession(0.0, 5.0, 1.0), o, 1500))
        assertNull(a.current)
        assertEquals(Alignment.Change.FOUND, a.onFix(MapFromSession(0.02, 5.1, 1.0), o, 3000))
    }

    private fun found() = Alignment().also {
        it.onFix(MapFromSession(0.0, 1.0, 1.0), o, 0)
        it.onFix(MapFromSession(0.0, 1.0, 1.0), o, 1000)
        assertNotNull(it.current)
    }

    @Test fun contradictingFixStops() =
        found().let { assertEquals(Alignment.Change.LOST, it.onFix(MapFromSession(0.0, 3.0, 1.0), o, 2000)); assertNull(it.current) }

    @Test fun staleOrFarOrUntrackedStops() {
        assertEquals(Alignment.Change.NONE, found().onPose(true, P2(3.0, 0.0), 9000))
        assertEquals(Alignment.Change.LOST, found().onPose(true, o, 14000))
        assertEquals(Alignment.Change.LOST, found().onPose(true, P2(9.0, 0.0), 3000))
        assertEquals(Alignment.Change.LOST, found().onPose(false, o, 2000))
    }

    private val corner = listOf(P2(0.0, 0.0), P2(0.0, -4.0), P2(3.0, -4.0)) // north, then right

    @Test fun announcesStraightThenRight() {
        val r = Guide(corner, "Desk").update(o, north, 1000) as Guide.Result.Say
        assertTrue(r.text, r.text.startsWith("Go straight") && r.text.endsWith("then right."))
    }

    @Test fun announcesTurns() {
        assertEquals(Guide.Result.Say("Stop. Turn left."), Guide(corner, "").update(o, P2(1.0, 0.0), 1000))
        assertEquals(Guide.Result.Say("Stop. Turn around."), Guide(corner, "").update(o, P2(0.0, 1.0), 1000))
    }

    @Test fun offRoute() = assertEquals(Guide.Result.OffRoute, Guide(corner, "").update(P2(-1.5, -1.0), north, 1000))

    /** Someone who does what the voice says must reach the end without leaving the route. */
    @Test fun followingTheVoiceArrives() {
        val g = Guide(listOf(P2(1.25, 1.05), P2(1.95, 3.05), P2(2.15, 3.25), P2(3.65, 4.15), P2(4.55, 4.15),
            P2(5.65, 3.15), P2(5.95, 2.85), P2(6.15, 2.45), P2(6.55, 1.05)), "Desk")
        var p = P2(1.25, 1.05)
        var yaw = 1.0
        var turning = 0
        var now = 1000L
        val spoken = mutableListOf<String>()
        repeat(3000) {
            when (val r = g.update(p, P2(cos(yaw), sin(yaw)), now)) {
                is Guide.Result.Arrived -> { println("arrived after ${now / 1000}s: $spoken"); return }
                is Guide.Result.Say -> {
                    spoken += r.text
                    turning = if ("left" in r.text && "Turn" in r.text) -1 else if ("urn" in r.text) 1 else 0
                }
                Guide.Result.OffRoute -> fail("off route at $p after $spoken")
                Guide.Result.Quiet -> Unit
            }
            // +x to +z is a right turn seen from above
            if (turning != 0) yaw += turning * 40 * PI / 180 * 0.1 else p += P2(cos(yaw), sin(yaw)) * 0.07
            now += 100
        }
        fail("never arrived: $spoken")
    }

    private fun pose(ms: Long, x: Float, yaw: Float = 0f, ok: Boolean = true) = PoseSample(ok, ms,
        floatArrayOf(x, 0f, 0f), floatArrayOf(0f, sin(yaw / 2), 0f, cos(yaw / 2)), floatArrayOf(0f, 0f, -1f))

    @Test fun keyframes() {
        val k = KeyframePicker()
        assertFalse(k.want(pose(0, 0f)))
        assertTrue(k.want(pose(100, 0f)))
        assertFalse(k.want(pose(200, 0.1f)))
        assertTrue(k.want(pose(300, 0.4f)))
        assertFalse(k.want(pose(400, 0.9f, 0.3f))) // spinning fast: blurred
        assertFalse(k.want(pose(500, 0.9f, 0.3f, false)))
    }
}
