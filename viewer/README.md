# Comparison viewer

Shows what a modification does to pi4's cameras and points, next to pi4 itself and the ground truth.

```
python scripts/python/export_viewer.py     # write outputs/viewer/ (CPU, a few seconds per sequence)
python viewer/serve.py                     # open the printed address
```

| | |
|---|---|
| `serve.py` | small web server, Python standard library only |
| `app.js` | sequence and run menus, playback, comparison |
| `core/` | point cloud, cameras, lines, charts, file loading |
| `layers/` | one file per modification with something special to show (`ba.js`: solver steps, landmarks) |

**Adding a modification:** write its result as a `Run` (`src/pi4x/export/scene.py`). If it only changes poses,
depth scale/shift or focal length, that is all. For more, put data in `Run.extras["<name>"]` and add
`layers/<name>.js` to `LAYERS` in `app.js`; it is only shown for runs that have this data.

## License

Derived from the viewer of [Pi4](https://github.com/yyfz/Pi4) (CC BY-NC 4.0, `licenses/PI4.txt`), modified:
`core/controls.js`, `core/camera-follow.js` and `vendor/` are copied; `serve.py`, `core/data.js`,
`core/cloud.js`, `index.html` and `style.css` are adapted. three.js: MIT (`licenses/THREE.txt`).
