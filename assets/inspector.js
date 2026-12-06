(() => {
  const data = JSON.parse(document.getElementById("data").textContent);
  const get = id => document.getElementById(id);
  data.photo = get("left").querySelector(".base").getAttribute("src");
  const viewport = get("viewport");
  const right = get("right");
  const split = get("split");
  const play = get("play");
  const legend = get("legend");
  const zoom = get("zoom");
  const opacity = get("opacity");
  const scrub = get("scrub");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const [width, height] = data.size;
  const probe = get("probe");
  const surface = get("probe-surface");
  const panel = get("probe-panel");
  const lens = get("magnifier").getContext("2d");
  const samples = new WeakMap();
  const hiddenClasses = new Set();
  const selections = new Map();
  const variant = get("variant");
  let point = [Math.floor(width / 2), Math.floor(height / 2)];
  let inspecting = false;
  let queued = false;
  let stage = 0;
  let timer;
  let playing = false;

  function divider(value) {
    split.value = value;
    viewport.style.setProperty("--split", value + "%");
    get("before").hidden = value < 13;
    get("after").hidden = value > 87;
    split.setAttribute("aria-valuetext", value + "% left view");
  }

  function layer(side, photo, source) {
    const base = side.querySelector(".base");
    const image = side.querySelector(".layer");
    if (base.getAttribute("src") !== photo) base.src = photo;
    if (source && image.getAttribute("src") !== source) image.src = source;
    image.hidden = !source;
  }

  function swatch(color, name) {
    const entry = document.createElement("span");
    const square = document.createElement("i");
    square.className = "swatch";
    square.style.setProperty("--swatch", color);
    entry.append(square, document.createTextNode(name));
    return entry;
  }

  function detection(frame) {
    const boxes = get("boxes");
    boxes.replaceChildren();
    if (!frame.boxes) return;
    const groups = new Map();
    for (const [name, score, [x1, y1, x2, y2]] of frame.boxes) {
      const box = document.createElement("div");
      box.className = "box" + (y1 < height * .055 ? " near-top" : "");
      if (x1 > width * .82) box.classList.add("near-right");
      Object.assign(box.style, {left: x1 / width * 100 + "%", top: y1 / height * 100 + "%",
        width: (x2 - x1) / width * 100 + "%", height: (y2 - y1) / height * 100 + "%"});
      const label = document.createElement("b");
      label.textContent = name + " " + score.toFixed(2);
      if (x1 > width * .82 && groups.get(name)?.length % 2 === 1) label.className = "offset-tag";
      box.append(label);
      boxes.append(box);
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(box);
    }
    for (const [name, group] of groups) {
      const option = document.createElement("label");
      const check = document.createElement("input");
      check.type = "checkbox";
      check.checked = !hiddenClasses.has(name);
      group.forEach(box => box.hidden = !check.checked);
      check.addEventListener("change", () => {
        if (check.checked) hiddenClasses.delete(name);
        else hiddenClasses.add(name);
        group.forEach(box => box.hidden = !check.checked);
        queueProbe();
      });
      option.append(check, name + " (" + group.length + ")");
      legend.append(option);
    }
  }

  function stop() {
    clearTimeout(timer);
    playing = false;
    play.textContent = "Play sequence";
    play.setAttribute("aria-pressed", "false");
  }

  function pixels(img) {
    if (img.hidden || !img.complete || !img.naturalWidth) return null;
    const cached = samples.get(img);
    if (cached?.src === img.src) return cached.context;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", {willReadFrequently: true});
    context.drawImage(img, 0, 0, width, height);
    samples.set(img, {src: img.src, context});
    return context;
  }

  function activeFrame() {
    const current = data.stages[stage];
    return current.variants ? {...current, ...current.variants[selections.get(stage) ?? current.defaultVariant]} : current;
  }

  function describePixel(plane, x, y) {
    const current = activeFrame();
    if (plane === right && current.boxes) {
      const inside = current.boxes.filter(([label, , [x1, y1, x2, y2]]) =>
        !hiddenClasses.has(label) && x >= x1 && x <= x2 && y >= y1 && y <= y2);
      return inside.length ? inside.map(([label, score]) => label + " " + score.toFixed(2)).join(" · ")
        : "Outside a visible detection";
    }
    const mask = pixels(plane.querySelector(".layer"));
    if (!mask) return "";
    const [r, g, b, alpha] = mask.getImageData(x, y, 1, 1).data;
    if (!alpha) return current.pixel?.empty || "No overlay at this pixel";
    const hex = "#" + [r, g, b].map(channel => channel.toString(16).padStart(2, "0")).join("");
    return current.pixel?.colors?.[hex] || current.pixel?.hit || "Overlay pixel";
  }

  function renderProbe() {
    const view = get("left").querySelector(".view").getBoundingClientRect();
    const stageBounds = viewport.getBoundingClientRect();
    const [x, y] = point;
    const localX = view.left + (x + .5) / width * view.width - stageBounds.left;
    const localY = view.top + (y + .5) / height * view.height - stageBounds.top;
    const visible = localX >= 0 && localX <= stageBounds.width && localY >= 0 && localY <= stageBounds.height;
    const mark = get("reticle");
    mark.hidden = !visible;
    mark.style.left = localX + "px";
    mark.style.top = localY + "px";
    const plane = localX / stageBounds.width * 100 < +split.value ? get("left") : right;
    const photo = pixels(plane.querySelector(".base"));
    if (!photo) return;
    const [r, g, b] = photo.getImageData(x, y, 1, 1).data;
    const coordinate = "Pixel " + x + ", " + y;
    const color = "RGB " + [r, g, b].join(" / ");
    const output = describePixel(plane, x, y);
    get("probe-coordinate").textContent = coordinate;
    get("probe-color").textContent = color;
    get("probe-output").textContent = output;
    lens.imageSmoothingEnabled = false;
    const startX = Math.max(0, Math.min(width - 7, x - 3));
    const startY = Math.max(0, Math.min(height - 7, y - 3));
    lens.drawImage(photo.canvas, startX, startY, 7, 7, 0, 0, 70, 70);
    lens.strokeStyle = "#ecffa6";
    lens.strokeRect((x - startX) * 10 + .5, (y - startY) * 10 + .5, 9, 9);
    return [coordinate, color, output].filter(Boolean).join(". ");
  }

  function queueProbe() {
    if (!inspecting || queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      if (inspecting) renderProbe();
    });
  }

  function inspect(enabled) {
    inspecting = enabled;
    probe.setAttribute("aria-pressed", String(enabled));
    surface.hidden = panel.hidden = enabled === false;
    split.disabled = enabled;
    if (enabled) {
      stop();
      surface.focus({preventScroll: true});
      get("probe-announcement").textContent = renderProbe() || "";
    } else {
      probe.focus({preventScroll: true});
    }
  }

  function pointAt(event) {
    const bounds = get("left").querySelector(".view").getBoundingClientRect();
    point = [
      Math.min(width - 1, Math.max(0, Math.floor((event.clientX - bounds.left) / bounds.width * width))),
      Math.min(height - 1, Math.max(0, Math.floor((event.clientY - bounds.top) / bounds.height * height))),
    ];
    queueProbe();
  }

  probe.addEventListener("click", () => inspect(!inspecting));
  surface.addEventListener("pointermove", event => { if (event.pointerType === "mouse") pointAt(event); });
  surface.addEventListener("pointerdown", pointAt);
  surface.addEventListener("keydown", event => {
    if (event.key === "Escape") return inspect(false);
    const movement = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
    if (!movement) return;
    event.preventDefault();
    const step = event.shiftKey ? 16 : 1;
    point = point.map((value, axis) =>
      Math.min(data.size[axis] - 1, Math.max(0, value + movement[axis] * step)));
    get("probe-announcement").textContent = renderProbe() || "";
  });
  viewport.querySelectorAll("img").forEach(img => img.addEventListener("load", queueProbe));
  get("left").querySelector(".view").addEventListener("transitionend", queueProbe);
  addEventListener("resize", queueProbe);

  function show(index, sweep = false, positionOverride) {
    stage = index;
    const frame = activeFrame();
    scrub.value = index + 1;
    scrub.setAttribute("aria-valuetext", frame.name);
    get("variant-control").hidden = !frame.variants;
    if (frame.variants) {
      const options = frame.variants.map((setting, i) => new Option(setting.label, i));
      variant.replaceChildren(...options);
      variant.value = selections.get(index) ?? frame.defaultVariant;
    }
    get("opacity-control").hidden = !(frame.left || frame.right || frame.boxes);
    get("status").textContent = frame.status;
    get("before").textContent = data.before || "Original";
    get("after").textContent = frame.after || frame.name;
    layer(get("left"), data.photo, frame.left);
    layer(right, data.right || data.photo, frame.right);
    legend.replaceChildren();
    detection(frame);
    for (const [color, name] of frame.legend || []) legend.append(swatch(color, name));
    [...get("stages").children].forEach((button, i) =>
      button.setAttribute("aria-pressed", String(i === index)));
    right.classList.remove("reveal");
    const position = positionOverride ?? frame.position ?? 0;
    if (sweep && frame.sweep && !motion.matches) {
      divider(100);
      // Read layout once so the previously hidden layer starts at the right edge.
      right.getBoundingClientRect();
      right.classList.add("reveal");
    }
    divider(position);
    queueProbe();
  }

  for (const [index, frame] of data.stages.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = frame.name;
    button.addEventListener("click", () => { stop(); show(index, true); });
    get("stages").append(button);
  }
  scrub.max = data.stages.length;
  scrub.parentElement.hidden = data.stages.length < 2;
  scrub.addEventListener("input", () => { stop(); show(+scrub.value - 1); });
  variant.addEventListener("change", () => {
    stop();
    selections.set(stage, +variant.value);
    show(stage, false, +split.value);
  });

  function step(index) {
    show(index, true);
    timer = setTimeout(() => index + 1 === data.stages.length ? stop() : step(index + 1), 2100);
  }
  play.hidden = data.play === false;
  play.addEventListener("click", () => {
    if (playing) return stop();
    playing = true;
    play.setAttribute("aria-pressed", "true");
    play.textContent = "Pause sequence";
    step(0);
  });

  split.addEventListener("pointerdown", () => { stop(); right.classList.remove("reveal"); });
  split.addEventListener("input", () => { stop(); right.classList.remove("reveal"); divider(+split.value); });
  function setTool(control, property, value, suffix) {
    viewport.style.setProperty(property, value);
    get(control.id + "-value").textContent = suffix;
  }
  opacity.addEventListener("input", () => setTool(opacity, "--opacity", opacity.value / 100, opacity.value + "%"));
  zoom.addEventListener("input", () => {
    setTool(zoom, "--scale", zoom.value / 100, (zoom.value / 100).toFixed(2) + "×");
    queueProbe();
  });
  get("reset").addEventListener("click", () => {
    stop();
    hiddenClasses.clear();
    selections.clear();
    point = [Math.floor(width / 2), Math.floor(height / 2)];
    opacity.value = 76;
    zoom.value = 100;
    opacity.dispatchEvent(new Event("input"));
    zoom.dispatchEvent(new Event("input"));
    show(stage);
  });
  show(0);
})();
