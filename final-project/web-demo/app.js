const template = document.querySelector("#image-panel");
const inputPair = document.querySelector("#input-pair");
const pairStatus = document.querySelector("#pair-status");
const modelStatus = document.querySelector("#model-status");
const compareButton = document.querySelector(".compare-button");
const exampleButton = document.querySelector("#example-button");
const exampleSource = document.querySelector("#example-source");
const variantSelect = document.querySelector("#variant");
const seedSelect = document.querySelector("#seed");
const requirements = document.querySelector("#image-requirements");
const outputs = document.querySelectorAll("[data-model]");
const selectedImages = new Map();
const loading = new Set();
let modelSettings;
let comparing = false;
let loadingExample = false;
let revision = 0;

async function api(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "The local server couldn’t complete the request.");
  return result;
}

function upload(body, headers = {}) {
  return { method: "POST", body, headers: { "Content-Type": "application/octet-stream", ...headers } };
}

function resetResults() {
  revision += 1;
  for (const output of outputs) output.textContent = "No prediction yet";
  const configuration = modelSettings?.configurations.find(({ variant }) => variant === variantSelect.value);
  const label = configuration ? `${configuration.label} · seed ${seedSelect.value}` : `Trained models · seed ${modelSettings?.seed}`;
  modelStatus.textContent = modelSettings ? label : "Start the local demo server to run the models.";
  if (configuration) {
    requirements.textContent = configuration.variant.includes("radar")
      ? "Choose two aligned GeoTIFFs with 10 Sentinel-2 bands and Sentinel-1 VH in band 11."
      : "Choose two aligned Sentinel-2 GeoTIFFs with 10 optical bands.";
  }
}

function updatePairStatus() {
  const messages = [
    "Add an earlier and a later GeoTIFF.",
    "One image selected. Add the other date to complete the pair.",
    "Both images selected.",
  ];
  pairStatus.textContent = loading.size ? "Preparing image previews…" : messages[selectedImages.size];
  compareButton.disabled = !modelSettings || selectedImages.size !== 2 || !!loading.size || comparing || loadingExample;
  exampleButton.disabled = loadingExample;
  exampleSource.hidden = ![...selectedImages.values()].some((image) => image.example);
}

function addImagePanel(date) {
  const panel = template.content.querySelector("article").cloneNode(true);
  const heading = panel.querySelector("h3");
  const dropZone = panel.querySelector(".drop-zone");
  const hint = panel.querySelector(".drop-hint");
  const preview = panel.querySelector(".preview");
  const input = panel.querySelector("input");
  const choose = panel.querySelector(".choose-button");
  const fileName = panel.querySelector(".file-name");
  const remove = panel.querySelector(".remove-button");
  const error = panel.querySelector(".image-error");
  let request = 0;
  let dragDepth = 0;

  heading.id = `${date}-image`;
  heading.textContent = `${date === "earlier" ? "Earlier" : "Later"} image`;
  panel.setAttribute("aria-labelledby", heading.id);
  preview.alt = `${heading.textContent} preview`;
  input.setAttribute("aria-label", heading.textContent);
  choose.setAttribute("aria-label", `Choose ${date} image`);
  remove.setAttribute("aria-label", `Remove ${date} image`);

  function showError(message) {
    error.hidden = !message;
    error.textContent = message;
  }

  async function selectImages(files, example = false) {
    const selection = ++request;
    loading.delete(date);
    showError("");
    updatePairStatus();

    if (files.length !== 1) {
      showError("Choose one image for this date.");
      return;
    }

    const [file] = files;
    if (!/\.tiff?$/i.test(file.name)) {
      showError("Choose a GeoTIFF (.tif or .tiff).");
      return;
    }

    loading.add(date);
    updatePairStatus();
    try {
      const { image } = await api("/api/preview", upload(file));
      if (selection !== request) return;
      selectedImages.set(date, { file, example });
      preview.src = image;
      preview.hidden = false;
      hint.hidden = true;
      fileName.textContent = file.name;
      fileName.title = file.name;
      choose.textContent = "Replace image";
      choose.setAttribute("aria-label", `Replace ${date} image`);
      remove.hidden = false;
      resetResults();
    } catch (failure) {
      if (selection === request) showError(failure.message);
    } finally {
      if (selection === request) {
        loading.delete(date);
        updatePairStatus();
      }
    }
  }

  choose.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    if (input.files.length) selectImages(Array.from(input.files));
    input.value = "";
  });

  remove.addEventListener("click", () => {
    request += 1;
    loading.delete(date);
    selectedImages.delete(date);
    preview.removeAttribute("src");
    preview.hidden = true;
    hint.hidden = false;
    fileName.textContent = "";
    fileName.removeAttribute("title");
    choose.textContent = "Choose image";
    choose.setAttribute("aria-label", `Choose ${date} image`);
    choose.focus();
    remove.hidden = true;
    showError("");
    resetResults();
    updatePairStatus();
  });

  dropZone.addEventListener("dragenter", (event) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    dragDepth += 1;
    dropZone.classList.add("is-dragging");
  });

  dropZone.addEventListener("dragover", (event) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  });

  dropZone.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropZone.classList.remove("is-dragging");
  });

  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    dropZone.classList.remove("is-dragging");
    if (event.dataTransfer.files.length) selectImages(Array.from(event.dataTransfer.files));
  });

  inputPair.append(panel);
  return selectImages;
}

const selectEarlier = addImagePanel("earlier");
const selectLater = addImagePanel("later");

exampleButton.addEventListener("click", async () => {
  loadingExample = true;
  updatePairStatus();
  const before = revision;
  try {
    const files = await Promise.all(modelSettings.years.map(async (year) => {
      const response = await fetch(`/api/example/${year}`);
      if (!response.ok) throw new Error("The example imagery couldn’t be loaded.");
      return new File([await response.blob()], `Year${year}.tif`, { type: "image/tiff" });
    }));
    if (before === revision && !loading.size) {
      await Promise.all([selectEarlier([files[0]], true), selectLater([files[1]], true)]);
    }
  } catch (failure) {
    modelStatus.textContent = failure.message;
  } finally {
    loadingExample = false;
    updatePairStatus();
  }
});

const percentage = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 });

compareButton.addEventListener("click", async () => {
  const version = revision;
  const earlier = selectedImages.get("earlier").file;
  const later = selectedImages.get("later").file;
  const seed = seedSelect.value || modelSettings.seed;
  const query = new URLSearchParams({ variant: variantSelect.value, seed });
  comparing = true;
  modelStatus.textContent = "Running both models…";
  updatePairStatus();
  try {
    const result = await api(`/api/compare?${query}`, upload(new Blob([earlier, later]), { "X-Earlier-Bytes": String(earlier.size) }));
    if (version !== revision) return;
    for (const output of outputs) {
      const { overlay, pixels } = result.models[output.dataset.model];
      const image = new Image();
      image.alt = "Later image with predicted mine expansion highlighted in amber";
      image.src = overlay;
      const label = document.createElement("p");
      label.textContent = `${pixels.toLocaleString()} pixels flagged (${percentage.format(pixels / result.valid_pixels)} of valid pixels)`;
      output.replaceChildren(image, label);
    }
    modelStatus.textContent = `Seed ${seed} · Models disagree on ${percentage.format(result.different_pixels / result.valid_pixels)} of valid pixels. Amber marks predicted expansion.`;
  } catch (failure) {
    if (version === revision) modelStatus.textContent = failure.message;
  } finally {
    comparing = false;
    updatePairStatus();
  }
});

function updateSeeds() {
  const previousSeed = seedSelect.value;
  const { seeds } = modelSettings.configurations.find(({ variant }) => variant === variantSelect.value);
  seedSelect.replaceChildren(...seeds.map((seed) => new Option(seed, seed)));
  if (seeds.includes(Number(previousSeed))) seedSelect.value = previousSeed;
  resetResults();
}

variantSelect.addEventListener("change", updateSeeds);
seedSelect.addEventListener("change", resetResults);

api("/api/settings").then((settings) => {
  modelSettings = settings;
  const benchmark = settings.configurations.length > 0;
  document.querySelector("#project-name").textContent = benchmark ? "EuroMineNet benchmark" : "Björkdal pilot";
  document.querySelector("#example-years").textContent = `${settings.example_name}, ${settings.years.join(" and ")}`;
  document.querySelector("#radar-source").hidden = !benchmark;
  document.querySelector("#bench-format").hidden = !benchmark;
  if (benchmark) {
    exampleButton.remove();
    variantSelect.replaceChildren(...settings.configurations.map(({ label, variant }) => new Option(label, variant)));
    document.querySelector("#model-options").hidden = false;
    updateSeeds();
  } else {
    exampleButton.hidden = !settings.example;
    resetResults();
  }
  updatePairStatus();
}).catch(resetResults);
