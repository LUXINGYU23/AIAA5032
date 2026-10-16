import assert from 'node:assert/strict';
import test from 'node:test';
import {bindResearchContext,readResearchContext} from './research-context.js';

test('research snapshots are session scoped, copied and cleared at turn end', () => {
  const value = {observed_cut:4,posterior:{alpha:[1,2]}};
  bindResearchContext('/a',value);
  value.posterior.alpha[0] = 99;
  const copy = readResearchContext('/a') as typeof value;
  assert.equal(copy.posterior.alpha[0],1);
  copy.posterior.alpha[0] = 100;
  assert.equal((readResearchContext('/a') as typeof value).posterior.alpha[0],1);
  assert.throws(()=>readResearchContext('/b'),/unavailable/);
  bindResearchContext('/a');
  assert.throws(()=>readResearchContext('/a'),/unavailable/);
});
