import test from 'node:test';
import assert from 'node:assert/strict';
import { mimeFor, parseRange } from '../src/lib/media.ts';

test('parseRange：无 Range 头返回 null（200 全量）', () => {
  assert.equal(parseRange(null, 100), null);
  assert.equal(parseRange('', 100), null);
});

test('parseRange：闭区间与开放结尾', () => {
  assert.deepEqual(parseRange('bytes=0-9', 100), { start: 0, end: 9 });
  assert.deepEqual(parseRange('bytes=90-', 100), { start: 90, end: 99 });
  assert.deepEqual(parseRange('bytes=0-1000', 100), { start: 0, end: 99 });
});

test('parseRange：后缀区间取最后 N 字节', () => {
  assert.deepEqual(parseRange('bytes=-10', 100), { start: 90, end: 99 });
  assert.deepEqual(parseRange('bytes=-1000', 100), { start: 0, end: 99 });
});

test('parseRange：非法/越界/多段都判 invalid（416）', () => {
  assert.equal(parseRange('bytes=0-9,20-29', 100), 'invalid');
  assert.equal(parseRange('items=0-9', 100), 'invalid');
  assert.equal(parseRange('bytes=100-', 100), 'invalid');
  assert.equal(parseRange('bytes=50-10', 100), 'invalid');
  assert.equal(parseRange('bytes=-', 100), 'invalid');
  assert.equal(parseRange('bytes=0-9', 0), 'invalid');
});

test('mimeFor：常见扩展名与未知兜底', () => {
  assert.equal(mimeFor('a.MP4'), 'video/mp4');
  assert.equal(mimeFor('a.avif'), 'image/avif');
  assert.equal(mimeFor('a.unknown'), 'application/octet-stream');
});
