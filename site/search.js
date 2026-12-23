// The retrieval pipeline of src/finrag/{index,retrieve}.py, for the browser.
// site/check.mjs compares it with the Python version.

const RRF_K = 60;
const CANDIDATES = 30;
const BGE_PREFIX = "Represent this sentence for searching relevant passages: ";
const ALIASES = { google: "alphabet", youtube: "alphabet", azure: "microsoft" };

export const tokenize = (text) => text.toLowerCase().match(/\p{Nd}[\p{Nd},.]*\p{Nd}|[\p{L}\p{N}_]+/gu) ?? [];

const words = (text) => text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [];

function companyName(title) {
  const name = words(title.toLowerCase().replace(/annual report$/, "")).filter((word) => !/^\p{Nd}+$/u.test(word));
  return (name[0] === "the" ? name.slice(1) : name).join(" ");
}

export function companiesMentioned(query, titles) {
  const found = words(query);
  const text = ` ${[...found, ...found.filter((w) => Object.hasOwn(ALIASES, w)).map((w) => ALIASES[w])].join(" ")} `;
  return titles.flatMap((title, i) => (text.includes(` ${companyName(title)} `) ? [i] : []));
}

export function fuse(rankings) {
  const scores = new Map();
  for (const ranking of rankings) {
    ranking.forEach((item, i) => scores.set(item, (scores.get(item) ?? 0) + 1 / (RRF_K + i + 1)));
  }
  return [...scores.keys()].sort((a, b) => scores.get(b) - scores.get(a) || a - b);
}

// BM25 Okapi with the defaults of the rank_bm25 package.
class Bm25 {
  constructor(texts, k1 = 1.5, b = 0.75, epsilon = 0.25) {
    const documents = texts.map(tokenize);
    const average = documents.reduce((sum, tokens) => sum + tokens.length, 0) / documents.length;
    this.size = documents.length;
    this.k1 = k1;
    this.postings = new Map();
    this.norms = documents.map((tokens) => k1 * (1 - b + (b * tokens.length) / average));
    documents.forEach((tokens, i) => {
      const counts = new Map();
      for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
      for (const [token, count] of counts) {
        if (!this.postings.has(token)) this.postings.set(token, []);
        this.postings.get(token).push([i, count]);
      }
    });
    this.idf = new Map();
    let total = 0;
    for (const [token, posting] of this.postings) {
      const value = Math.log(this.size - posting.length + 0.5) - Math.log(posting.length + 0.5);
      this.idf.set(token, value);
      total += value;
    }
    const floor = (epsilon * total) / this.idf.size;
    for (const [token, value] of this.idf) if (value < 0) this.idf.set(token, floor);
  }

  scores(query) {
    const scores = new Float64Array(this.size);
    for (const token of tokenize(query)) {
      const idf = this.idf.get(token);
      for (const [i, count] of this.postings.get(token) ?? []) {
        scores[i] += (idf * count * (this.k1 + 1)) / (count + this.norms[i]);
      }
    }
    return Float32Array.from(scores);
  }
}

export class Searcher {
  // vectors: one int8 vector per chunk, stored back to back.
  constructor({ titles, chunks }, vectors) {
    this.titles = titles;
    this.chunks = chunks.map(([source, page, text]) => ({ source, page, text }));
    this.vectors = vectors;
    this.dimensions = vectors.length / chunks.length;
    this.indexed = this.chunks.map((chunk) => `${titles[chunk.source]}\n${chunk.text}`);
    this.bm25 = new Bm25(this.indexed);
    this.models = null;
  }

  async loadModels({ pipeline, AutoTokenizer, AutoModelForSequenceClassification }, onProgress) {
    const options = { dtype: "q8", progress_callback: onProgress };
    const reranker = "Xenova/ms-marco-MiniLM-L-6-v2";
    const [embed, tokenizer, rerank] = await Promise.all([
      pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", options),
      AutoTokenizer.from_pretrained(reranker),
      AutoModelForSequenceClassification.from_pretrained(reranker, options),
    ]);
    this.models = { embed, tokenizer, rerank };
  }

  // Without the models this is keyword search with company routing.
  async search(query, { k = 5, onRerank = () => {} } = {}) {
    const dense = this.models ? await this.#denseScores(query) : null;
    const rankings = [dense, this.bm25.scores(query)].filter(Boolean);
    const sources = companiesMentioned(query, this.titles);
    const lists = [];
    const total = CANDIDATES * (sources.length || 1);
    for (const source of sources.length ? sources : [null]) {
      const order = fuse(rankings.map((scores) => this.#top(scores, source))).slice(0, CANDIDATES);
      lists.push((this.models ? await this.#rerank(query, order, (done) => onRerank(lists.length * CANDIDATES + done, total)) : order).slice(0, k));
    }
    const longest = Math.max(...lists.map((list) => list.length));
    return Array.from({ length: longest }, (_, tier) => lists.map((list) => list[tier]))
      .flat()
      .filter((item) => item !== undefined);
  }

  #top(scores, source) {
    const allowed = this.chunks.flatMap((chunk, i) => (source === null || chunk.source === source ? [i] : []));
    return allowed.sort((a, b) => scores[b] - scores[a] || a - b).slice(0, CANDIDATES);
  }

  async #denseScores(query) {
    const { data } = await this.models.embed(BGE_PREFIX + query, { pooling: "cls", normalize: true });
    const scores = new Float32Array(this.chunks.length);
    for (let i = 0, at = 0; i < scores.length; i++) {
      let sum = 0;
      for (let d = 0; d < this.dimensions; d++, at++) sum += this.vectors[at] * data[d];
      scores[i] = sum;
    }
    return scores;
  }

  async #rerank(query, order, onProgress) {
    const { tokenizer, rerank } = this.models;
    const relevance = [];
    for (let start = 0; start < order.length; start += 10) {
      onProgress(start);
      const texts = order.slice(start, start + 10).map((i) => this.indexed[i]);
      const inputs = tokenizer(Array(texts.length).fill(query), { text_pair: texts, padding: true, truncation: true });
      relevance.push(...(await rerank(inputs)).logits.data);
    }
    return order.map((item, i) => [item, relevance[i]]).sort((a, b) => b[1] - a[1]).map(([item]) => item);
  }
}
