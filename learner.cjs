'use strict';
const fs = require('node:fs');
const fsp = require('node:fs/promises');

// offsets[i]부터 offsets[i+1] 직전까지가 한 문서다 (개행 포함).
async function buildIndex(file, chunkSize = 64 * 1024) {
  const offsets = [0];
  let pos = 0;
  for await (const buf of fs.createReadStream(file, { highWaterMark: chunkSize })) {
    for (let i = buf.indexOf(10); i !== -1; i = buf.indexOf(10, i + 1)) offsets.push(pos + i + 1);
    pos += buf.length;
  }
  if (pos !== offsets.at(-1)) offsets.push(pos);
  return offsets;
}
async function* documents(file, offsets, from = 0, to = offsets.length - 1) {
  if (![from, to].every(Number.isSafeInteger) || from < 0 || from > to || to >= offsets.length)
    throw new RangeError('잘못된 문서 범위');
  const h = await fsp.open(file, 'r');
  try {
    for (let i = from; i < to; i++) {
      const start = offsets[i], end = offsets[i + 1];
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start)
        throw new RangeError('잘못된 바이트 오프셋');
      const data = Buffer.alloc(end - start);
      for (let n = 0; n < data.length;) {
        const { bytesRead } = await h.read(data, n, data.length - n, start + n);
        if (!bytesRead) throw new Error('파일이 인덱스보다 짧습니다');
        n += bytesRead;
      }
      yield data.toString('utf8').replace(/\r?\n$/u, '');
    }
  } finally { await h.close(); }
}
function tokens(text) {
  return text.normalize('NFC').toLowerCase().match(/[\p{L}\p{M}\p{N}]+|[^\s]/gu) || [];
}
function add(map, token) { map.set(token, (map.get(token) || 0) + 1); }
async function train(docs) {
  const uni = new Map(), bi = new Map();
  for await (const doc of docs) {
    let prev;
    for (const word of tokens(doc)) {
      add(uni, word);
      if (prev !== undefined) {
        if (!bi.has(prev)) bi.set(prev, new Map());
        add(bi.get(prev), word);
      }
      prev = word;
    }
  }
  return { uni, bi };
}
function predict(model, prompt, k = 5) {
  if (!Number.isSafeInteger(k) || k < 1) throw new RangeError('k는 양의 정수여야 합니다');
  const counts = model.bi.get(tokens(prompt).at(-1)) || model.uni;
  const total = [...counts.values()].reduce((a, b) => a + b, 0);
  return [...counts].sort(([a, x], [b, y]) => y - x || (a < b ? -1 : a > b ? 1 : 0)).slice(0, k)
    .map(([token, count]) => ({ token, count, probability: count / total }));
}
module.exports = { buildIndex, documents, tokens, train, predict };
