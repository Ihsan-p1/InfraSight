"""Mark the reference card by hand when the detector missed it or picked the wrong thing.

Kept out of app.py, which is already near its size limit.
"""
from typing import Optional, Tuple

import cv2
import streamlit as st


def manual_reference_form(res, key: str) -> Optional[Tuple[int, int, int, int]]:
    """Show a card-box form for one result. Returns the box when the user submits it."""
    height, width = res.original_rgb.shape[:2]
    # A toggle, not a popover: every number change reruns the script, and a popover
    # closes on rerun, so only one corner could be entered per opening.
    if st.toggle("Mark the card by hand", key=f"{key}_open"):
        st.caption(
            f"Photo is {width} x {height} px. Enter the card's corners in pixels: top-left "
            "(x1, y1) and bottom-right (x2, y2). The blue box shows what will be used."
        )
        c1, c2, c3, c4 = st.columns(4)
        x1 = c1.number_input("x1", 0, width, 0, key=f"{key}_x1")
        y1 = c2.number_input("y1", 0, height, 0, key=f"{key}_y1")
        x2 = c3.number_input("x2", 0, width, min(width, 200), key=f"{key}_x2")
        y2 = c4.number_input("y2", 0, height, min(height, 125), key=f"{key}_y2")

        preview = res.original_rgb.copy()
        cv2.rectangle(preview, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255),
                      max(2, width // 300))
        st.image(preview, use_container_width=True)

        if x2 <= x1 or y2 <= y1:
            st.warning("x2 must be greater than x1, and y2 greater than y1.")
            return None
        if st.button("Measure with this box", key=f"{key}_go"):
            return int(x1), int(y1), int(x2), int(y2)
    return None


def remeasure(pipeline, i: int, res) -> None:
    """Measure result `i` again from a hand-marked card box, if the user gave one."""
    bbox = manual_reference_form(res, key=f"manual_{i}")
    if bbox is None:
        return
    new = pipeline.analyze(res.original_rgb, reference_bbox=bbox)
    if new is None:
        st.error("No pothole found at the current Confidence Threshold.")
        return
    # ponytail: a re-measured photo is shown but not saved to history; the upload, and
    # its GPS, are gone by now. Re-upload it if it has to be kept.
    new.image_name = res.image_name
    st.session_state["batch_results"][i] = new
    st.rerun()
