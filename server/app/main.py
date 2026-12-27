"""HTTP API. Run: uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import json
import logging
import secrets
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, ValidationError

from . import config, mapping
from .depth import create
from .localize import FeatureMap, localize
from .mapping import BLOCKED, FREE
from .routing import Grid
from .store import Site

log = logging.getLogger("nav")
estimator = create()
_build_lock = threading.Lock()
_building: set[str] = set()


def check_key(x_api_key: str = Header(default="")):
    if config.API_KEY and not secrets.compare_digest(x_api_key.encode(), config.API_KEY.encode()):
        raise HTTPException(401, "Wrong or missing X-API-Key")


app = FastAPI(title="Indoor navigation")
Key = [Depends(check_key)]


class Camera(BaseModel):
    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float
    cy: float
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    t: list[float] = Field(min_length=3, max_length=3)
    q: list[float] = Field(min_length=4, max_length=4)


class Destination(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    x: float
    z: float


class RouteRequest(BaseModel):
    x: float
    z: float
    destination: str


class Edit(BaseModel):
    x0: float
    z0: float
    x1: float
    z1: float
    blocked: bool


def get_site(site: str, must_exist=True) -> Site:
    try:
        s = Site(site)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if must_exist and not s.exists():
        raise HTTPException(404, "No such site")
    return s


def places(s: Site) -> list[dict]:
    """Saved places in map coordinates. Places in a part of the walk that did not fit are left out."""
    return [dict(name=d["name"], x=d.get("map_x", d["x"]), z=d.get("map_z", d["z"]))
            for d in s.read("destinations", []) if not d.get("lost")]


def parse_camera(camera: str) -> dict:
    try:
        return Camera.model_validate_json(camera).model_dump()
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_input=False))


def _version(s: Site, name: str) -> int:
    p = s.dir / name
    if not p.exists():
        raise HTTPException(409, "This site has no finished map yet")
    return p.stat().st_mtime_ns


@lru_cache(maxsize=4)
def _features(path: Path, version: int):
    with np.load(path) as z:
        return FeatureMap(z)


def load_grid(s: Site) -> Grid:
    _version(s, "grid.npz")
    with np.load(s.dir / "grid.npz") as z:
        return Grid(z, s.read("edits", []))


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/sites/{site}/start", dependencies=Key)
def start(site: str):
    """Begin a new mapping walk. Deletes any earlier map with the same name."""
    s = get_site(site, False)
    if site in _building:
        raise HTTPException(409, "Still building")
    s.reset()
    return {"ok": True}


@app.post("/sites/{site}/keyframes", dependencies=Key)
def keyframe(site: str, image: UploadFile = File(...), camera: str = Form(...)):
    s, cam = get_site(site), parse_camera(camera)
    if site in _building:
        raise HTTPException(409, "Still building")
    data = image.file.read()
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8) is None:
        raise HTTPException(422, "Not a readable image")
    return {"count": s.add_keyframe(data, cam)}


@app.post("/sites/{site}/destinations", dependencies=Key)
def add_destination(site: str, d: Destination):
    s = get_site(site)
    rest = [x for x in s.read("destinations", []) if x["name"] != d.name]
    s.write("destinations", rest + [d.model_dump()])
    return {"ok": True}


@app.get("/sites/{site}/destinations", dependencies=Key)
def destinations(site: str):
    return places(get_site(site))


@app.post("/sites/{site}/build", dependencies=Key)
def build(site: str, reuse_depth: bool = False):
    """reuse_depth keeps depth maps from the last build instead of running the model again."""
    s = get_site(site)
    with _build_lock:
        if site in _building:
            return {"state": "building"}
        _building.add(site)
    s.write("status", dict(state="building", step="Starting", progress=0.0))

    def run():
        try:
            info = mapping.build(s, estimator, lambda step, p: s.write(
                "status", dict(state="building", step=step, progress=round(p, 2))), reuse_depth)
            s.write("status", dict(state="ready", **info))
        except Exception as e:
            log.exception("Build failed")
            s.write("status", dict(state="failed", error=str(e)))
        finally:
            _building.discard(site)

    threading.Thread(target=run, daemon=True).start()
    return {"state": "building"}


@app.get("/sites/{site}/status", dependencies=Key)
def status(site: str):
    s = get_site(site)
    st = s.read("status", dict(state="mapping"))
    if st["state"] == "building" and site not in _building:
        st = dict(state="failed", error="The server restarted during the build; start it again")
    return st | {"captured": len(s.read("frames", []))}


@app.post("/sites/{site}/localize", dependencies=Key)
def localize_(site: str, image: UploadFile = File(...), camera: str = Form(...)):
    s, cam = get_site(site), parse_camera(camera)
    fmap = _features(s.dir / "features.npz", _version(s, "features.npz"))
    data = image.file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(422, "Not a readable image")
    began = time.time()
    r = localize(fmap, img, cam)
    took = time.time() - began
    if r["ok"]:
        x, _, z = r["position"]
        log.warning("POSITION %s ok: x=%.2f z=%.2f, %d matches, %.1f s", site, x, z, r["inliers"], took)
    else:
        log.warning("POSITION %s failed: %s, %.1f s", site, {k: v for k, v in r.items() if k != "ok"}, took)
        # Keep the last few pictures that failed, to see why (data/<site>/failed)
        folder = s.dir / "failed"
        folder.mkdir(exist_ok=True)
        name = f"{int(time.time())}-{r['reason']}"
        (folder / f"{name}.jpg").write_bytes(data)
        (folder / f"{name}.json").write_text(json.dumps(cam | r))
        for old in sorted(folder.iterdir())[:-40]:
            old.unlink()
    return r


@app.post("/sites/{site}/route", dependencies=Key)
def route(site: str, r: RouteRequest):
    s = get_site(site)
    goal = next((d for d in places(s) if d["name"] == r.destination), None)
    if goal is None:
        raise HTTPException(404, "No such destination")
    path = load_grid(s).route((r.x, r.z), (goal["x"], goal["z"]))
    return {"ok": path is not None, "waypoints": path or []}


@app.post("/sites/{site}/edits", dependencies=Key)
def add_edit(site: str, e: Edit):
    s = get_site(site)
    s.write("edits", s.read("edits", []) + [e.model_dump()])
    return {"ok": True}


@app.delete("/sites/{site}/edits", dependencies=Key)
def undo_edit(site: str):
    s = get_site(site)
    s.write("edits", s.read("edits", [])[:-1])
    return {"ok": True}


@app.get("/sites/{site}/map", dependencies=Key)
def map_info(site: str):
    g = load_grid(get_site(site))
    h, w = g.state.shape
    return dict(x=float(g.origin[0]), z=float(g.origin[1]), cell=g.cell, width=w, height=h)


@app.get("/sites/{site}/map.png", dependencies=Key)
def map_png(site: str):
    """White: walkable. Light grey: floor too close to something. Dark: blocked. Mid grey: unknown."""
    g = load_grid(get_site(site))
    img = np.full((*g.state.shape, 3), 150, np.uint8)
    img[g.state == FREE] = (222, 222, 222)
    img[g.ok] = (255, 255, 255)
    img[g.state == BLOCKED] = (50, 40, 40)
    return Response(cv2.imencode(".png", img)[1].tobytes(), media_type="image/png")


@app.get("/sites/{site}/mesh.ply", dependencies=Key)
def mesh_ply(site: str):
    p = get_site(site).dir / "mesh.ply"
    if not p.exists():
        raise HTTPException(409, "No 3D model yet. Build the map again.")
    return FileResponse(p, media_type="application/octet-stream", filename=f"{site}.ply")


@app.get("/view3d", response_class=HTMLResponse)
def view3d():
    return (Path(__file__).parent / "view3d.html").read_text()


@app.get("/view", response_class=HTMLResponse)
def view():
    return (Path(__file__).parent / "view.html").read_text()
