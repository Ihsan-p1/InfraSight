# Gradio notes (installed: 6.17.3)

Read from the installed package (`venv/Lib/site-packages/gradio`, docstrings and source) on
2026-12-17. The interface plan builds the whole workspace as one `gr.HTML`; these notes cover
the parts of Gradio that design uses. "Measured" means a spike run in the browser pane on
6.17.3; everything else is Inspection of the source.

## Why 6.17.3 and not the newest

gradio 6.20 and later require `huggingface_hub>=1.2` (6.33.1 wants `>=1.16`).
`transformers` 4.57.3, which loads Depth Anything V2, requires `huggingface_hub<1.0`.
6.17.3 (PyPI, 2026-06-07) is the newest gradio that accepts `huggingface_hub` 0.36.0, so
the measuring stack stays untouched. Moving to a newer gradio means moving to transformers
5.x first and re-checking the depth numbers. `tests/test_gradio_env.py` fails if the pins
drift or transformers stops importing beside gradio.

The same install pinned `pyarrow==25.0.0`: pyarrow 26 raises
`pyarrow requires NumPy 2.0 or newer` on import (`pyarrow/lib.pyx`), and the venv keeps
NumPy 1.26.4.

## gr.HTML: the workspace

`gr.HTML(value, html_template="${value}", css_template="", js_on_load=..., apply_default_css=True, head=None, padding=False, server_functions=None, **props)`.

- `js_on_load` runs once per mount with `element`, `trigger`, `props`, `watch`, `upload`
  and, when `server_functions` is given, `server`.
- `trigger("act", data)` fires a custom event. Python listens with `ws.act(fn, inputs, outputs)`
  (custom names resolve through `HTML.__getattr__`). The payload arrives as
  `gr.EventData._data`. Measured: round trip 47-119 ms on this laptop; the first event
  after start takes 1.8-3.2 s.
- `watch("value", fn)` runs after the template re-renders, which is where the client
  re-applies its own UI state (open drawer, focus). Measured: focus returns to the control
  the user changed (surface, hole checkbox, rate field).
- `upload(file)` returns `{path, url}` for a browser `File`: the route for the photo upload.
- `apply_default_css=False` keeps Gradio's prose styles off the table. `container=False`
  drops the block frame. The wrapper `.html-container` still carries padding; the app CSS
  zeroes it (it pushed the page to 920 px).
- `@children` cannot sit inside an HTML tag, so native Gradio inputs cannot be placed
  inside a custom panel.

## Page-level CSS, head and theme

`launch(css=..., head=..., js=..., theme=...)`. In 6.x these moved from `gr.Blocks()` to
`launch()`.

- Gradio's global checkbox style (`appearance: none`, white tick on a clear ground) made
  checked boxes look empty. The app resets `appearance`, `background` and `border` for its
  own checkboxes.
- Light mode: Gradio follows the browser's colour scheme unless the URL has
  `?__theme=light`. Measured: `launch(js="() => {...}")` did not run in 6.17.3, although it
  did in 6.33.1. A `<script>` passed through `launch(head=...)` that adds `?__theme=light`
  works in both, and it runs before the page draws.
- The footer is hidden with CSS so the workspace fits one 900 px screen.

## Files and photos

- `gr.set_static_paths(paths=[...])` serves files in place at
  `/gradio_api/file=<absolute path>`. Every file under a listed directory is reachable over
  the network, so only the sample folder is listed.
- Measured: photos inlined as base64 made each change take 1.2-2.0 s; served by URL it is
  under 200 ms.
- `launch(ssr_mode=None)` follows the `GRADIO_SSR_MODE` environment variable (`blocks.py`,
  `_resolve_ssr_mode`); the app passes `False`.
- `launch(max_file_size="10mb")` caps uploads (the page promises 10 MB).
- `allowed_paths` serves extra folders and carries the same exposure warning.

## Events, progress and the queue

- `show_progress="hidden"` on the listener. The default `"full"` veils the output, which
  for one page-sized `gr.HTML` means the whole page flashes on every click.
- `queue(default_concurrency_limit=1)` is the default: one model run at a time per event.
  Keep it, because the GPU holds one model run.
- `gr.State(value, time_to_live=None)` holds per-visitor state. It is deleted when the tab
  closes or reloads. This is the hosted demo's inspection store. Returning `gr.skip()` skips
  updating both the `gr.HTML` output and `gr.State` (`blocks.py`, `postprocess_data`).
- Failed `queue/join` calls (`Blocks-IWJfIfJH.js`, `index-CTFdGFMX.js`): HTTP 500, 502 (non-JSON
  body) and 503 yield `stage: "error"` with `broken` false, which throws inside `Blocks`, sets
  `loading_status.status = "error"` (rendering `.error` inside `[data-testid="status-tracker"]`)
  and runs `.failure(None, None, None, js=...)` in the browser. A cut connection (`fetch` network
  error or broken SSE) sets `broken: true`, skips `.failure()`, moves `status-tracker` from
  `pending` (`.progress-text`) back to `complete` without updating `value`, and starts a 2 s
  reconnect loop that reloads the page once the server answers again. `gr.HTML`'s `js_on_load`
  only receives `{value, label, visible}` in `props`, not `loading_status`.

## ZeroGPU (`spaces` 0.53.0)

`@spaces.GPU` or `@spaces.GPU(duration=45)` wraps the function that needs CUDA; `size`
is `"large"` (default) or `"xlarge"`. Locally the decorator does nothing. Only the model
call is wrapped, not the page rendering.

## Community leads for this version

- gradio-app/gradio#13528 (closed 2026-06-30, after 6.17.3): a second `gr.HTML` with
  `js_on_load` failed when it loaded a third-party script through `head`. The fix,
  #13529, makes `js_on_load` wait for in-flight head scripts. The workspace is a single
  `gr.HTML` with no external scripts, so it does not hit this. Do not add a second
  script-loading `gr.HTML` on 6.17.3.
- gradio-app/gradio#12951: breaking changes in 6.x around `Group`, `elem_classes` and `css`.
  Another reason the app styles its own markup rather than Gradio's components.
