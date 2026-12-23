// Fails if keyword search in the browser code differs from the Python version.
// Run after site/build.py: node site/check.mjs
import { readFileSync } from "node:fs";
import { Searcher } from "./search.js";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const vectors = read("../_site/data/vectors.bin");
const searcher = new Searcher(
  JSON.parse(read("../_site/data/chunks.json")),
  new Int8Array(vectors.buffer, vectors.byteOffset, vectors.length),
);
const cases = JSON.parse(read("../data/site-check.json"));
let failures = 0;
for (const [question, expected] of cases) {
  const actual = await searcher.search(question);
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    failures++;
    console.error(`${question}\n  python ${expected}\n  js     ${actual}`);
  }
}
console.log(`${cases.length - failures} of ${cases.length} questions give the same passages`);
process.exit(failures ? 1 : 0);
