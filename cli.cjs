'use strict';
const fs = require('node:fs/promises');
const { buildIndex, documents, train, predict } = require('./learner.cjs');
const usage = '사용법: node cli.cjs index <말뭉치> <새 인덱스> | doc <말뭉치> <인덱스> <0부터 시작하는 번호> | train <말뭉치> <인덱스> <새 모델> | predict <모델> "<문맥>" [k]';
const json = async f => JSON.parse(await fs.readFile(f, 'utf8'));
const save = (f, v) => fs.writeFile(f, JSON.stringify(v), {flag: 'wx'});
async function run([cmd, ...a], print = console.log) {
  if (cmd === 'index' && a.length === 2) {
    await save(a[1], await buildIndex(a[0]));
  } else if (cmd === 'doc' && a.length === 3) {
    const i = Number(a[2]);
    for await (const text of documents(a[0], await json(a[1]), i, i + 1)) print(text);
  } else if (cmd === 'train' && a.length === 3) {
    const { uni, bi } = await train(documents(a[0], await json(a[1])));
    await save(a[2], { uni: [...uni], bi: [...bi].map(([w, counts]) => [w, [...counts]]) });
  } else if (cmd === 'predict' && (a.length === 2 || a.length === 3)) {
    const data = await json(a[0]);
    const model = { uni: new Map(data.uni), bi: new Map(data.bi.map(([w, pairs]) => [w, new Map(pairs)])) };
    print(JSON.stringify(predict(model, a[1], a.length === 3 ? Number(a[2]) : 5), null, 2));
  } else throw new Error(usage);
}
module.exports = { run };
if (require.main === module) run(process.argv.slice(2)).catch(e => { console.error(e.message); process.exitCode = 1; });
