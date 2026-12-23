// The 3D view of one hole: a block of road at true scale that can be turned and zoomed. Plain WebGL,
// no library (docs/stack/gradio.md: this page loads no outside scripts). app.py puts this file in
// front of view.js, which calls solidView(canvas).show(...). Heights, sizes and words come from Python.
function solidView(canvas) {
  const gl = canvas.getContext("webgl", { antialias: true, preserveDrawingBuffer: true });
  if (!gl) return null;
  const START = { yaw: -0.35, pitch: 0.72, zoom: 1 };
  const cam = Object.assign({}, START);
  let mesh = null, want = null, look = { colour: false, span: 50, deep: 10 };

  const shader = (type, text) => { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); return s; };
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, `
    attribute vec3 at; attribute vec3 normal; attribute vec3 skin; uniform mat4 view; varying vec3 n; varying vec3 s; varying float h;
    void main() { gl_Position = view * vec4(at, 1.0); n = normal; s = skin; h = -at.z; }`));
  // skin = (u, v, kind): 0 road surface, 1 the block's cut sides, 2 and 3 the ruler's dark and light 5 cm.
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `
    precision mediump float; varying vec3 n; varying vec3 s; varying float h;
    uniform sampler2D photo; uniform float colour; uniform float deep;
    vec3 ramp(float t) { return t < 0.5 ? mix(vec3(.87,.92,.97), vec3(.26,.57,.78), t * 2.0) : mix(vec3(.26,.57,.78), vec3(.03,.19,.42), t * 2.0 - 1.0); }
    void main() {
      float light = 0.62 + 0.5 * max(dot(normalize(n), normalize(vec3(-0.5, 0.45, 0.75))), 0.0);
      vec3 c = s.z > 2.5 ? vec3(.97) : s.z > 1.5 ? vec3(.07) : s.z > 0.5 ? vec3(.36,.35,.34) * light
        : mix(texture2D(photo, s.xy).rgb * light * 1.12, ramp(clamp(h / deep, 0.0, 1.0)) * light, colour);
      gl_FragColor = vec4(c, 1.0);
    }`));
  gl.linkProgram(program); gl.useProgram(program);
  const buffers = { at: gl.createBuffer(), normal: gl.createBuffer(), skin: gl.createBuffer(), index: gl.createBuffer() };
  const uniform = (name) => gl.getUniformLocation(program, name);
  const texture = gl.createTexture();
  gl.enable(gl.DEPTH_TEST);

  const picture = (url) => new Promise((ok, bad) => { const i = new Image(); i.onload = () => ok(i); i.onerror = bad; i.src = url; });

  function build(hole, grid) {
    const pad = document.createElement("canvas"); pad.width = grid.width; pad.height = grid.height;
    const ink = pad.getContext("2d"); ink.drawImage(grid, 0, 0);
    const px = ink.getImageData(0, 0, grid.width, grid.height).data, nx = grid.width, ny = grid.height;
    const at = [], normal = [], skin = [], index = [];
    const dx = hole.w / (nx - 1), dy = hole.d / (ny - 1);
    const height = (i, j) => { const k = (Math.min(ny - 1, Math.max(0, j)) * nx + Math.min(nx - 1, Math.max(0, i))) * 4; return -(px[k] * 256 + px[k + 1]) / 65535 * hole.deep; };
    // x to the right, y away from the viewer, z up; row 0 of the grid is the far side.
    const put = (x, y, z, a, b, c, u, v, kind) => { at.push(x, y, z); normal.push(a, b, c); skin.push(u, v, kind); return at.length / 3 - 1; };
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++)
      put(i * dx - hole.w / 2, hole.d / 2 - j * dy, height(i, j), (height(i - 1, j) - height(i + 1, j)) / (2 * dx), (height(i, j + 1) - height(i, j - 1)) / (2 * dy), 1, i / (nx - 1), j / (ny - 1), 0);
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) { const a = j * nx + i; index.push(a, a + nx, a + 1, a + 1, a + nx, a + nx + 1); }
    const quad = (p, n, kind) => { const k = p.map((q) => put(q[0], q[1], q[2], n[0], n[1], n[2], 0, 0, kind)); index.push(k[0], k[1], k[2], k[0], k[2], k[3]); };
    const X = hole.w / 2, Y = hole.d / 2, base = -(look.deep + 2);
    quad([[-X, -Y, 0], [-X, -Y, base], [X, -Y, base], [X, -Y, 0]], [0, -1, 0], 1);
    quad([[X, Y, 0], [X, Y, base], [-X, Y, base], [-X, Y, 0]], [0, 1, 0], 1);
    quad([[-X, Y, 0], [-X, Y, base], [-X, -Y, base], [-X, -Y, 0]], [-1, 0, 0], 1);
    quad([[X, -Y, 0], [X, -Y, base], [X, Y, base], [X, Y, 0]], [1, 0, 0], 1);
    for (let k = 0; (k + 1) * 5 <= hole.w; k++) { const x = -X + k * 5; quad([[x, -Y + 1.1, .06], [x, -Y, .06], [x + 5, -Y, .06], [x + 5, -Y + 1.1, .06]], [0, 0, 1], k % 2 ? 3 : 2); }
    for (const [name, data] of [["at", at], ["normal", normal], ["skin", skin]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name]); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      const place = gl.getAttribLocation(program, name); gl.enableVertexAttribArray(place); gl.vertexAttribPointer(place, 3, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.index); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(index), gl.STATIC_DRAW);
    return index.length;
  }

  function matrix(aspect) {
    // Orbit camera around the hole. The distance comes from the photo's largest hole, so a small hole looks small.
    const far = look.span * 2.35 / cam.zoom, cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch), cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const back = [sy * cp, -cy * cp, sp], right = [cy, sy, 0], up = [-sy * sp, cy * sp, cp];
    const eye = back.map((b, i) => b * far + (i === 2 ? -look.deep * 0.35 : 0)), dot = (a) => a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2];
    const f = 1 / Math.tan(0.31), n = far * 0.05, z = far * 4, g = aspect < 1.2 ? f * aspect / 1.2 : f;
    const v = [[right[0], up[0], back[0], 0], [right[1], up[1], back[1], 0], [right[2], up[2], back[2], 0], [-dot(right), -dot(up), -dot(back), 1]];
    const p = (c) => [c[0] * g / aspect, c[1] * g, c[2] * (z + n) / (n - z) + c[3] * 2 * z * n / (n - z), -c[2]];
    return new Float32Array(v.flatMap(p));
  }

  function draw() {
    const ratio = Math.min(devicePixelRatio || 1, 2), w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(.925, .93, .94, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!mesh) return;
    gl.uniformMatrix4fv(uniform("view"), false, matrix(w / h));
    gl.uniform1f(uniform("colour"), look.colour ? 1 : 0); gl.uniform1f(uniform("deep"), look.deep);
    gl.drawElements(gl.TRIANGLES, mesh, gl.UNSIGNED_SHORT, 0);
  }

  function turn(yaw, pitch, zoom) {
    cam.yaw += yaw; cam.pitch = Math.min(1.55, Math.max(0.12, cam.pitch + pitch)); cam.zoom = Math.min(4, Math.max(0.6, cam.zoom * zoom)); draw();
  }
  let held = null;
  canvas.addEventListener("pointerdown", (ev) => { held = [ev.clientX, ev.clientY]; canvas.setPointerCapture(ev.pointerId); });
  canvas.addEventListener("pointermove", (ev) => { if (held) { turn((held[0] - ev.clientX) * 0.008, (ev.clientY - held[1]) * 0.006, 1); held = [ev.clientX, ev.clientY]; } });
  for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, () => { held = null; });
  canvas.addEventListener("wheel", (ev) => { ev.preventDefault(); turn(0, 0, Math.exp(-ev.deltaY * 0.0012)); }, { passive: false });
  canvas.addEventListener("keydown", (ev) => {
    const move = { ArrowLeft: [0.12, 0, 1], ArrowRight: [-0.12, 0, 1], ArrowUp: [0, 0.1, 1], ArrowDown: [0, -0.1, 1], "+": [0, 0, 1.15], "=": [0, 0, 1.15], "-": [0, 0, 1 / 1.15] }[ev.key];
    if (move) { ev.preventDefault(); turn(...move); }
  });
  new ResizeObserver(draw).observe(canvas);

  return {
    camera: cam,
    free() { const x = gl.getExtension("WEBGL_lose_context"); x && x.loseContext(); },
    reset() { Object.assign(cam, START); draw(); },
    // hole: {texture, height, w, d, deep}; scene: {span, deep} of the photo's largest hole; colour: depth colours or the photo.
    async show(hole, scene, colour) {
      look = Object.assign({ colour }, scene);
      const key = [hole.height, hole.deep, scene.deep].join(); // a newly typed depth is a new surface
      if (want === key) { draw(); return; } // drawn already, or on its way
      want = key; mesh = null; draw();
      let photo, grid;
      try { [photo, grid] = await Promise.all([picture(hole.texture), picture(hole.height)]); } catch (e) { want = null; throw e; }
      if (want !== key) return; // another hole was chosen while these loaded
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, photo);
      for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
      mesh = build(hole, grid);
      canvas.dataset.drawn = key; draw();
    },
  };
}
