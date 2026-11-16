// Exercise the generated offline gallery controls without starting a browser/GPU.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const path = require('path');
const elements = new Map();
function element(id) {
  return { id, children: [], value: id === 'zoom' ? '85' : '', style: {}, clientWidth: 1100,
    classList: { toggle() {} }, append(child) { this.children.push(child); } };
}
const document = {
  getElementById(id) { if (!elements.has(id)) elements.set(id, element(id)); return elements.get(id); },
  createElement() { return element('button'); }
};
const context = { document, location: { hash: '' }, console };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'gallery.js'), 'utf8'), context);
const nav = elements.get('nav');
assert.equal(nav.children.length, 19);
for (const button of nav.children) {
  button.onclick();
  for (const id of ['svg', 'png', 'doc']) {
    assert(fs.existsSync(path.resolve(__dirname, '..', elements.get(id).href)), id);
  }
  assert(elements.get('figure').src.endsWith('.svg'));
}
elements.get('zoom').value = '120';
elements.get('zoom').oninput();
assert.equal(elements.get('figure').style.width, '1632px');
elements.get('fit').onclick();
assert(Number(elements.get('zoom').value) >= 45);
console.log('19 gallery selections, download/document links, zoom and fit controls passed.');
