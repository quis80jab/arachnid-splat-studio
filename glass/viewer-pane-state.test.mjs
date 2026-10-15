// Expand / fold state of the viewer panes (viewer-rail-state paneViewState): the 3D SLAM preview
// borrowed by the Studio page must expand and restore cleanly at any time.
import test from 'node:test';
import assert from 'node:assert/strict';
import {paneViewState} from './viewer-rail-state.js';

const BAG = 'bag-viewer-pane', SPLAT = 'splat-viewer-pane';
const run = (actions, s = {}) => actions.reduce(paneViewState, s);

test('expand toggles; restore leaves a normal, unfolded pane', () => {
  let s = run([{type: 'expand', id: BAG, visible: true}]);
  assert.deepEqual(s[BAG], {expanded: true, folded: false});
  s = run([{type: 'expand', id: BAG, visible: true}], s);
  assert.deepEqual(s[BAG], {expanded: false, folded: false});
  // Repeated expand / restore never drifts into another state.
  for (let i = 0; i < 9; i++) s = paneViewState(s, {type: 'expand', id: BAG, visible: true});
  assert.deepEqual(s[BAG], {expanded: true, folded: false});
});

test('expanding a folded pane unfolds it (no empty overlay); folding an expanded pane restores it', () => {
  let s = run([{type: 'fold', id: BAG}, {type: 'expand', id: BAG, visible: true}]);
  assert.deepEqual(s[BAG], {expanded: true, folded: false});
  s = paneViewState(s, {type: 'fold', id: BAG});
  assert.deepEqual(s[BAG], {expanded: false, folded: true});
  s = paneViewState(s, {type: 'fold', id: BAG});
  assert.deepEqual(s[BAG], {expanded: false, folded: false});
});

test('only one pane is expanded; a hidden pane (Studio hides the rail) cannot expand', () => {
  let s = run([{type: 'expand', id: SPLAT, visible: false}]);
  assert.equal(s[SPLAT].expanded, false, 'the LichtFeld pane in the hidden rail stays put');
  s = run([{type: 'expand', id: SPLAT, visible: true}, {type: 'expand', id: BAG, visible: true}]);
  assert.equal(s[SPLAT].expanded, false); assert.equal(s[BAG].expanded, true);
});

test('Esc, reset (node switch / page exit / pane returned) and hidden all restore', () => {
  for (const action of [{type: 'escape'}, {type: 'reset'}, {type: 'hidden', id: BAG}]) {
    const s = run([{type: 'fold', id: SPLAT}, {type: 'expand', id: BAG, visible: true}, action]);
    assert.equal(s[BAG].expanded, false, action.type);
    assert.equal(s[SPLAT].folded, true, `${action.type} keeps other panes' fold`);
  }
  const s0 = {[BAG]: {expanded: true, folded: false}};
  paneViewState(s0, {type: 'escape'});
  assert.equal(s0[BAG].expanded, true, 'pure: input state is not mutated');
});
