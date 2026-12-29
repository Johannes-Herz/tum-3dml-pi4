"""Write results for the browser viewer in viewer/.

scene.py  what every sequence has: images, pi4's point cloud, ground truth, and a list of runs
ba.py     the bundle-adjustment runs: replays the solver and keeps every step

A new modification needs a function that returns `Run`s. If it only changes poses, the viewer needs no change.
"""
