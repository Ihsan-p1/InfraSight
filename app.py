"""InfraSight: measure potholes from one photo. The Gradio entry point, locally and on the Space.

The whole workspace is one gr.HTML (gradio_app/page.py); Python owns every number and
view.js sends the user's changes back with trigger("act", ...).

Run: venv/Scripts/python.exe app.py   (http://localhost:7860)
"""
import json

import gradio as gr

from gradio_app import measure
from gradio_app.page import page, page_data

DATA = page_data()
# Credited CC BY samples with their stored page data (scripts/build_samples.py): a click
# shows them without spending a GPU call.
SAMPLES = {s["id"]: s for s in json.loads((measure.SAMPLE_DIR / "index.json").read_text(encoding="utf-8"))}
gr.set_static_paths(paths=[measure.SAMPLE_DIR])
CSS = (measure.SAMPLE_DIR.parent / "style.css").read_text(encoding="utf-8")
# One script for the page's one gr.HTML: the 3D view first, view.js calls it.
JS = "\n".join((measure.SAMPLE_DIR.parent / name).read_text(encoding="utf-8") for name in ("solid.js", "view.js"))
# Gradio follows the browser's dark scheme unless the URL asks for light; launch(js=...) did
# not run on 6.17.3, a head script does, and before the page draws (docs/stack/gradio.md).
FORCE_LIGHT = ("<script>(() => { document.documentElement.lang = 'id'; const u = new URL(location.href); "
               "if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); "
               "location.replace(u); } })();</script>")


def _dispatch(state, latest, action, allow_upload):
    seq = measure.whole(action.get("seq")) if isinstance(action, dict) else None
    if seq is not None and seq > latest[0]:
        latest[0] = seq
    if not allow_upload and isinstance(action, dict) and action.get("type") == "upload":
        # Uploads belong on the single-slot measure queue, not the click queue.
        action = {"seq": seq} if seq is not None else {}
    html, next_state = measure.act(state, action, SAMPLES, DATA)
    # A slow upload that finishes after a newer action must not overwrite it.
    if seq is not None and seq < latest[0]:
        return gr.skip(), gr.skip()
    return html, next_state


def act(state, latest, evt: gr.EventData):
    return _dispatch(state, latest, evt._data, allow_upload=False)


def run_measure(state, latest, evt: gr.EventData):
    return _dispatch(state, latest, evt._data, allow_upload=True)


with gr.Blocks(fill_height=True, fill_width=True, title="Ukur lubang jalan · InfraSight") as demo:
    state = gr.State(dict(measure.START))
    latest = gr.State([0])
    ws = gr.HTML(page(dict(measure.START), SAMPLES, DATA, measure.url), js_on_load=JS,
                 apply_default_css=False, padding=False, container=False)
    # A full-page progress veil flashed on every click; the drop zone says "Mengukur foto…" instead.
    # "multiple" queues quick clicks; the default drops any action fired while one is running.
    ws.act(act, [state, latest], [ws, state], show_progress="hidden", trigger_mode="multiple")
    # Measuring has its own queue: in the shared one, a photo held up every visitor's clicks.
    ws.measure(run_measure, [state, latest], [ws, state], show_progress="hidden", concurrency_id="measure",
               concurrency_limit=1).failure(None, None, None,
                                            js="() => window.dispatchEvent(new Event('infrasight-fail'))")

if __name__ == "__main__":
    # Without ssr_mode Gradio follows GRADIO_SSR_MODE, which a host can set; the page was only
    # ever checked rendered in the browser.
    demo.launch(css=CSS, head=FORCE_LIGHT, max_file_size="10mb", allowed_paths=[str(measure.OUT_DIR)],
                ssr_mode=False)
