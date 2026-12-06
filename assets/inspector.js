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
    const [width, height] = data.size;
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
      check.checked = true;
      check.addEventListener("change", () => group.forEach(box => box.hidden = !check.checked));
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

  function show(index, sweep = false) {
    stage = index;
    const frame = data.stages[index];
    scrub.value = index + 1;
    scrub.setAttribute("aria-valuetext", frame.name);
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
    const position = frame.position ?? 0;
    if (sweep && frame.sweep && !motion.matches) {
      divider(100);
      // Read layout once so the previously hidden layer starts at the right edge.
      right.getBoundingClientRect();
      right.classList.add("reveal");
    }
    divider(position);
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
  zoom.addEventListener("input", () => setTool(zoom, "--scale", zoom.value / 100, (zoom.value / 100).toFixed(2) + "×"));
  get("reset").addEventListener("click", () => {
    stop();
    opacity.value = 76;
    zoom.value = 100;
    opacity.dispatchEvent(new Event("input"));
    zoom.dispatchEvent(new Event("input"));
    show(stage);
  });
  show(0);
})();
