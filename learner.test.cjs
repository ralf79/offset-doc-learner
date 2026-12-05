'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { run } = require('./cli.cjs');
const { buildIndex, documents, train, predict, tokens } = require('./learner.cjs');
function temp(t) {
  const file = path.join(__dirname, '.test-' + randomUUID());
  t.after(() => fs.rm(file, { force: true }));
  return file;
}
async function list(it) { const out = []; for await (const x of it) out.push(x); return out; }

test('1바이트 청크, CRLF, 빈 줄, 마지막 개행 없음 및 범위 읽기', async t => {
  const f = temp(t);
  await fs.writeFile(f, '한글\r\n\n끝🌱');
  const idx = await buildIndex(f, 1);
  assert.deepEqual(idx, [0, 8, 9, 16]);
  assert.deepEqual(await list(documents(f, idx, 1, 3)), ['', '끝🌱']);
  assert.deepEqual(await list(documents(f, idx, 0, 1)), ['한글']);
  await assert.rejects(list(documents(f, idx, 3, 4)), RangeError);
});
test('빈 파일과 마지막 개행의 문서 수', async t => {
  const f = temp(t); await fs.writeFile(f, '');
  assert.deepEqual(await buildIndex(f), [0]);
  await fs.writeFile(f, 'a\n');
  assert.deepEqual(await buildIndex(f), [0, 2]);
});
test('토큰 정규화와 문장 부호', () => {
  assert.deepEqual(tokens('가  HELLO!'), ['가', 'hello', '!']);
});
test('조건부 확률, 상위 k개 및 문서 경계', async () => {
  const m = await train(['a b', 'a c', 'a b']);
  assert.deepEqual(predict(m, '이전 a', 1), [{token:'b', count:2, probability:2/3}]);
  assert.equal(m.bi.has('b'), false);
  assert.deepEqual(predict(m, 'b'), predict(m, '낯선 문맥'));
  assert.deepEqual(predict(m, '', 1), [{token:'a', count:3, probability:0.5}]);
});
test('동률 정렬, 빈 모델, 잘못된 후보 수', async () => {
  assert.deepEqual(predict(await train(['z a']), '').map(x => x.token), ['a','z']);
  const m = await train([]);
  assert.deepEqual(predict(m, '안녕'), []);
  assert.throws(() => predict(m, '', 0), RangeError);
});
test('빠른 시작 CLI: 인덱스, 문서 조회, 모델 저장 및 예측', async t => {
  const idx = temp(t), model = temp(t), sample = path.join(__dirname, 'sample.txt');
  const output = [];
  const cli = (...args) => run(args, line => output.push(line));
  await cli('index', sample, idx);
  await cli('doc', sample, idx, '1');
  assert.equal(output.pop(), '오늘 날씨가 맑아요');
  await cli('train', sample, idx, model);
  await cli('predict', model, '오늘 날씨가', '3');
  const rows = JSON.parse(output.pop());
  assert.deepEqual(rows.map(r => [r.token, r.probability]), [['좋아요',0.5],['맑아요',0.25],['추워요',0.25]]);
});
