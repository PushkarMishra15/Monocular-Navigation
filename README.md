# Monocular Navigation (NavGuide)

Indoor voice navigation for blind people, using one ordinary phone camera. You map a place once by walking through it. After that, the app finds its position on the map and speaks directions.

> **Prototype: use it only with a sighted guide.** It assumes the place looks exactly as it did when it was mapped. It does not see people, moved furniture or closed doors.

| Folder | What it is |
|---|---|
| [`navigate`](navigate) | Android app (Kotlin, ARCore) |
| [`server`](server) | Map building, position finding and routes (Python, FastAPI, MapAnything) |

Setup and use: see [`server/README.md`](server/README.md).
