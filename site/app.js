import { Searcher, tokenize } from "./search.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const $ = (id) => document.getElementById(id);
const status = (text) => ($("status").textContent = text);

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function passage(tag, heading, text, isMarked) {
  const card = element(tag, "", "passage");
  const body = element("p", "", "text");
  body.tabIndex = 0;
  for (const part of text.split(/(\p{Nd}[\p{Nd},.]*\p{Nd}|[\p{L}\p{N}_]+)/u)) {
    body.append(isMarked(part) ? element("mark", part) : part);
  }
  card.append(element("h3", heading), body);
  return card;
}

// Live search

const COMMON = new Set("a an and are as at by did do does for from how in is it its many much of on or the to was were what when which who with".split(" "));
let corpus;
let models;
let latest = 0;

async function fetchOk(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
}

async function loadCorpus() {
  const [chunks, vectors] = await Promise.all([
    fetchOk("data/chunks.json").then((response) => response.json()),
    fetchOk("data/vectors.bin").then((response) => response.arrayBuffer()),
  ]);
  return new Searcher(chunks, new Int8Array(vectors));
}

async function loadModels(searcher) {
  const loaded = new Map();
  const transformers = await import(TRANSFORMERS);
  transformers.env.backends.onnx.wasm.proxy = true; // run in a worker, so the page stays responsive
  await searcher.loadModels(transformers, ({ status: stage, name, file, loaded: bytes }) => {
    if (stage !== "progress") return;
    loaded.set(name + file, bytes);
    const total = [...loaded.values()].reduce((sum, value) => sum + value, 0);
    status(`Keyword results are below. Downloading the search models: ${Math.round(total / 1e6)} of about 57 MB.`);
  });
}

function show(searcher, query, found) {
  const wanted = new Set(tokenize(query).filter((word) => !COMMON.has(word)));
  $("passages").replaceChildren(
    ...found.map((i) => {
      const { source, page, text } = searcher.chunks[i];
      return passage("li", `${searcher.titles[source]}, page ${page}`, text, (word) => wanted.has(word.toLowerCase()));
    }),
  );
}

async function run(query) {
  const turn = ++latest;
  const current = () => turn === latest;
  let searcher;
  try {
    status("Loading the reports.");
    searcher = await (corpus ??= loadCorpus());
  } catch {
    corpus = undefined;
    status("The reports could not be loaded. Check your connection and search again.");
    return;
  }
  if (!searcher.models) {
    const found = await searcher.search(query);
    if (current()) {
      show(searcher, query, found);
      status("Keyword results are below. Loading the search models.");
    }
  }
  try {
    await (models ??= loadModels(searcher));
    if (!current()) return;
    const start = performance.now();
    const found = await searcher.search(query, {
      onRerank: (done, total) => current() && status(`Keyword results are below. Reranking: ${done} of ${total} passages read.`),
    });
    if (!current()) return;
    show(searcher, query, found);
    const seconds = ((performance.now() - start) / 1000).toFixed(1);
    status(`${found.length} passages, best first. Full search took ${seconds} seconds in your browser.`);
  } catch (error) {
    console.error(error);
    models = undefined;
    if (current()) status("The search models could not be loaded, so these are keyword results only. Search again to retry.");
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = $("question").value.trim();
  if (query) run(query);
});
$("examples").addEventListener("click", ({ target }) => {
  if (target.tagName !== "BUTTON") return;
  $("question").value = target.textContent;
  run(target.textContent);
});

// Recorded answers

function showAnswer(record) {
  const parts = [element("p", record.abstained ? "I could not find this in the reports." : record.answer, "reply")];
  if (record.correction) parts.push(element("p", record.correction, "wrong"));
  for (const warning of record.warnings) parts.push(element("p", `Flagged: ${warning}`, "note"));
  if (record.searched_for !== record.question) parts.push(element("p", `Searched for: ${record.searched_for}`, "note"));
  const figures = new Set((record.answer.replace(/\[\d+\]/g, "").match(/\d[\d,.]*\d/g) ?? []).filter((n) => !/^20\d\d$/.test(n)));
  for (const { number, title, page, text } of record.sources) {
    parts.push(passage("section", `[${number}] ${title}, page ${page}`, text, (word) => figures.has(word)));
  }
  $("answer").replaceChildren(...parts);
}

const { model, answers } = await fetchOk("answers.json").then((response) => response.json());
$("model").textContent = model;
for (const record of answers) {
  const button = element("button");
  button.type = "button";
  button.append(element("small", record.note), record.question);
  button.addEventListener("click", () => {
    for (const other of $("questions").children) other.setAttribute("aria-pressed", String(other === button));
    showAnswer(record);
  });
  $("questions").append(button);
}
$("questions").firstElementChild.click();
