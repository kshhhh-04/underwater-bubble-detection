# Demo video script (target ~4 min)

Record the screen with OBS or the Windows Game Bar (Win+G). Use 1080p and your voice.

| Time | Show | Say (roughly) |
|---|---|---|
| 0:00–0:20 | README in the editor | "This is my AI-assisted bubble detection system. It's a Streamlit web app with OpenCV, a YOLO detector option and a custom multi-object tracker." |
| 0:20–0:45 | `streamlit run app.py`, browser opens | "Task 1: I upload an MP4." Upload `samples/real_bubbles_cam2.mp4` (real tank footage from the BURST research project) and play a few seconds of the input. |
| 0:45–1:30 | Sidebar, then click **Process video** | Point out the detector choice (YOLOv8 vs OpenCV) and the confidence threshold. While it runs: "Each bubble gets a box, an ID, its diameter in px, speed in px/s and a confidence score (Task 2, 4, 5). The dashboard on top updates live (Task 6)." |
| 1:30–2:15 | Results: metric row + annotated video | "Total unique bubbles: tracked across frames with Hungarian matching. A bubble is only counted once it has been tracked for 4 frames, which filters noise (Task 3). Visible now, average and max size and speed." Pause the video on a frame with several bubbles. |
| 2:15–2:50 | Output video + Analytics | Play the output video next to the input; pause on a frame with several bubbles and read out one bubble's ID, size and speed. Download the processed video. |
| 2:50–3:30 | Switch to Classical, run again; back to README | "The classical detector needs no training but picks up sand and noise on real footage. So I trained YOLOv8n on real data: BURST's research YOLOv4, trained on hand-labelled bubbles, labelled the frames, which I spot-checked. I trained on camera 1 and tested on camera 2: precision 0.97, recall 0.90, mAP50 0.94." |
| 3:30–4:00 | README results tables | "End to end, my model counts 31 bubbles, the same as the research model, with matching size and speed, at ~17× the speed. On synthetic ground truth, speed is within 2%. Next: mm calibration and more varied footage." |

Likely interview questions to prepare:
* Why teacher labels instead of hand labels? (fast, from a model trained on hand labels; spot-checked; can be corrected in CVAT)
* Why test on the other camera? (no leakage: consecutive frames from one video are near-duplicates)
* Why background subtraction + contrast check? (moving + bright rim = bubble; caustics are low contrast)
* How is confidence computed in classical mode? (shape score: circularity, solidity, aspect, contrast)
* How do you avoid double counting? (min_hits confirmation, constant-velocity prediction, gating)
* How would you convert to real units? (calibration target at the bubble plane → mm/px)
* What breaks it? (camera motion, dense overlapping plumes, strong lighting changes)
