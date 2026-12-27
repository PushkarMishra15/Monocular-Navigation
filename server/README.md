# NavGuide: indoor voice navigation prototype

An Android app (ARCore) and a FastAPI server (MapAnything). You map a place once by walking through it. After that, the app finds its position on the map and speaks directions.

**Use it with a sighted guide only.** The design assumes the place looks exactly as it did when it was mapped. It does not see people, moved furniture, closed doors or wet floors.

## 1. Server

Python 3.11 or later (check with `python3 --version`; on a Mac, `uv venv --python 3.12` is the easy way). An Apple silicon Mac or an NVIDIA GPU is best for building maps.

```bash
cd server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-depth.txt
NAV_API_KEY=choose-a-key uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Depth comes from MapAnything, which has its own folder and Python environment next to the project (its packages clash with the server's). Install it once (4.9 GB of weights, about 13 GB of memory while a map is built):

```bash
mkdir ../../navguide-mapanything && cd ../../navguide-mapanything
git clone --depth 1 https://github.com/facebookresearch/map-anything.git
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch torchvision ./map-anything
mkdir model && cd model
for f in config.json model.safetensors; do curl -L -o $f https://huggingface.co/facebook/map-anything-apache/resolve/main/$f; done
```

`NAV_MAPANYTHING_DIR` changes the folder. `NAV_DEPTH_MODEL=depthpro2-s` goes back to Depth Pro 2. Find your computer's address with `ipconfig getifaddr en0` on a Mac.

Tests (these use simulated depth, so they do not need a depth model):

```bash
pip install -r requirements-dev.txt && pytest
```

## 2. App

Open the `navigate` folder in Android Studio, let it sync, and run it on a [phone that supports ARCore](https://developers.google.com/ar/devices). The phone and the server must be on the same Wi-Fi.

## 3. Map a place

1. Enter the server address (such as `http://192.168.1.10:8000`), the key and a site name. Press **Start mapping**. This deletes any earlier map with that name.
2. Hold the phone upright at chest height, tilted slightly down so the floor is visible. Walk slowly, **both ways**, because views from the opposite direction do not match.
3. At each destination, type its name and press **Save this place**.
4. Press **Finish mapping and build**.
5. Open `http://<server>:8000/view` on a computer. Drag boxes over stairs, glass and anything the camera missed. Do this every time.

6. Open `http://<server>:8000/view3d` to see the 3D model.

For a fuller 3D model, start standing up, stay 1 to 3 m from things, move slowly, and avoid filling the picture with a blank wall. The build status lists `skipped_frames`: pictures left out because their scale could not be trusted.

To rebuild without running the depth model again: `curl -X POST -H "X-API-Key: KEY" "http://localhost:8000/sites/SITE/build?reuse_depth=true"`

Start with one corridor on one floor. ARCore drifts on long walks, and one map covers one floor only.

## 4. Navigate

Press **Show places to go**, choose one, stand still and turn slowly until you hear "Position found".

## How it works

| Step | Where | What |
|---|---|---|
| Camera poses | Phone | ARCore, in metres |
| Depth | Server, once | MapAnything on up to 32 keyframes together, using the phone's focal length and ARCore poses |
| Scale correction | Server, once | Median ratio between points triangulated from ARCore motion and the predicted depth |
| Walkable grid | Server, once | 10 cm cells; never-seen cells count as not walkable; 40 cm clearance |
| Position | Server, every 1.5 s | SIFT matching, PnP, then a check that "up" agrees with the phone |
| Tracking between fixes | Phone | ARCore |
| Route | Server | A* that prefers the middle of the free space |
| Voice | Phone | Android text-to-speech |

The app says "Stop" when ARCore loses tracking, when a position fix contradicts the current one by more than 0.6 m or 10 degrees, or after 12 s or 8 m without a good fix.

Settings are in `server/app/config.py`.

## Licences

The MapAnything weights used here (`map-anything-apache`) are Apache 2.0. The Depth Pro 2 weights, now optional, are for non-commercial research only.
