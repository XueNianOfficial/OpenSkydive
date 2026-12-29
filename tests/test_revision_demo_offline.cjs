// Standard Node only. Verify browser payload without network, DOM, user profiles or control access.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const file = process.argv[2] || "artifacts/demo/index.html";
const html = fs.readFileSync(file, "utf8");
assert(html.includes("connect-src 'none'"));
assert(!/https?:\/\/|document\.cookie|localStorage|fetch\(|XMLHttpRequest|sendBeacon/.test(html));
const parts = html.match(/<script id="replay" type="application\/json">([\s\S]*?)<\/script>\s*<script>([\s\S]*?)<\/script>/);
assert(parts);
const data = JSON.parse(parts[1]);
new vm.Script(parts[2]);
assert.equal(data.cases.length, 4);
for (const image of data.images) {
    const png = Buffer.from(image, "base64");
    assert.equal(png.readUInt32BE(16), 80);
    assert.equal(png.readUInt32BE(20), 48);
}
let total=0, effects=0;
for (const c of data.cases) {
    assert(c.seed >= 32 && c.seed < 64);
    assert.equal(c.images.length, c.stamps.length);
    assert(c.stamps.every((x, i) => x < 0 && (!i || c.stamps[i-1] < x)));
    assert.deepEqual(Object.keys(c.writers), ["learned", "additive"]);
    for (const m of Object.values(c.writers)) {
        assert.equal(m.stream.length, c.images.length);
        m.stream.forEach((r, i) => {
            assert(r.keep.every(k => k >= 0 && k <= i));
            assert.equal(r.keep.length, i ? 2 : 1);
            if (i >= 2) {
                const z = m.stream[i-1].keep.concat([i]);
                const chosen = [[0,1],[0,2],[1,2]][r.scores.indexOf(Math.max(...r.scores))];
                assert.deepEqual(r.keep, chosen.map(j=>z[j]));
            }
        });
        assert.equal(m.branches.length, 56);
        const seen = new Set();
        for (const b of m.branches) {
            seen.add([b.request,b.swap,b.target,b.tick].join("/"));
            assert.equal(b.frames.length, data.horizon+c.lag);
            ++total;
            const base=m.branches.find(x=>x.request===b.request && x.swap===b.swap && x.target===-1);
            b.frames.forEach((f,t)=>{
                assert(data.images[f.image]);
                assert.equal(f.request, (b.tick < 0 || t < b.tick) ? b.request : b.target);
                if (t < c.lag) assert.equal(f.effect,null);
                else {
                    assert.deepEqual(f.effect,[t-c.lag,b.frames[t-c.lag].sent]);
                    ++effects;
                }
                if (t < b.tick) {
                    assert.equal(f.sent,base.frames[t].sent);
                    assert.equal(f.result,base.frames[t].result);
                    assert.equal(f.image,base.frames[t].image);
                }
                if (t >= data.horizon) {
                    assert.equal(f.sent,undefined);
                    return;
                }
                const s = data.outputs[f.result].scores[f.head];
                assert.equal(s.length,5);
                assert.equal(f.proposal,s.indexOf(Math.max(...s)));
                assert.equal(f.guard,f.sent!==f.proposal);
                assert(f.us.length===5 && f.us.every(v=>v>=0));
            });
        }
        assert.equal(seen.size, 56);
    }
}
console.log({cases:data.cases.length,images:data.images.length,branches:total,applied:effects});
