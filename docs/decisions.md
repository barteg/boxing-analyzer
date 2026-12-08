# Decisions

- 2026-12-06: COCO-17 YOLO11-L pose + ByteTrack, identity by torso/thigh colour histograms, because it runs at about 25 fps on a 4 GB GPU and handles two people well.
- 2026-12-06: Stance is decided once per person, not per frame, because image-x ordering of left/right joints is unreliable in three-quarter views.
- 2026-12-06: Punches are detected from the arm-extension curve, not wrist speed, because speed peaks merge in fast combinations.
- 2026-12-06: Guard is measured only during active boxing (within 2.5 s of a punch), because resting between rounds isn't a guard fault.
- 2026-12-06: "Correct way" clips and snapshot sheets are opt-in, because users didn't want sheets and corrections are noise for some.
- 2026-12-06: Personal data (names, heights, footage, logs) stays local in gitignored files, because the repo is public.
- 2026-12-08: Two-camera 3D self-calibrates from body keypoints (no checkerboard) with bone-length constancy in the refinement, because home sessions are filmed ad hoc with two phones; sync uses audio first, motion as fallback.
