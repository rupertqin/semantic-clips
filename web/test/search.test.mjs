import test from 'node:test';
import assert from 'node:assert/strict';
import {
  matchExpr,
  splitQuery,
  tagTokensText,
  termExpr,
  tokenize,
  tokensText,
} from '../src/lib/search.ts';

test('tokenize：连续汉字切重叠双字', () => {
  assert.deepEqual(tokenize('夜晚森林'), ['夜晚', '晚森', '森林']);
  assert.deepEqual(tokenize('雾'), ['雾']);
});

test('tokenize：英文/数字按词切，保留词内连接符', () => {
  assert.deepEqual(tokenize('B-roll 4K_test'), ['b-roll', '4k_test']);
  assert.deepEqual(tokenize('..hello..'), ['hello']);
});

test('tokenize：中英混排与去重保序', () => {
  assert.deepEqual(tokenize('夜晚 night 夜晚'), ['夜晚', 'night']);
});

test('tokensText 用空格连接，供 FTS 入库', () => {
  assert.equal(tokensText('夜晚森林'), '夜晚 晚森 森林');
  assert.equal(tokensText(''), '');
});

test('tagTokensText：标签名 + 其双字（让「字幕」命中「有字幕」）', () => {
  const value = tagTokensText(['有字幕']);
  assert.ok(value.split(' ').includes('有字幕'));
  assert.ok(value.split(' ').includes('有字'));
});

test('splitQuery：双字走 FTS，单字走 LIKE', () => {
  const two = splitQuery('夜晚 孤独');
  assert.deepEqual(two.ftsTerms, ['夜晚', '孤独']);
  assert.deepEqual(two.likeTerms, []);

  const one = splitQuery('雾');
  assert.deepEqual(one.ftsTerms, []);
  assert.deepEqual(one.likeTerms, ['雾']);
});

test('termExpr：同义词扩展后用 OR 连接并加引号', () => {
  const expr = termExpr('夜晚');
  assert.match(expr, /^\(/);
  assert.ok(expr.includes('"夜晚"'));
  assert.ok(expr.includes('"深夜"'));
});

test('termExpr：单个 token 不加括号', () => {
  assert.equal(termExpr('钢琴'), '"钢琴"');
});

test('matchExpr：多词 AND/OR 与引号转义', () => {
  const and = matchExpr(['夜晚', '孤独'], 'AND');
  assert.ok(and.includes(' AND '));
  const or = matchExpr(['夜晚', '孤独'], 'OR');
  assert.ok(or.includes(' OR '));
  assert.equal(matchExpr([]), '');
});
