import test from 'node:test';
import assert from 'node:assert/strict';
import {renderSourceProblem} from './source-access-ui.js';
function dom(){
 const doc={createElement(tag){return {tag,ownerDocument:doc,children:[],attributes:{},textContent:'',append(...c){this.children.push(...c)},replaceChildren(...c){this.children=c},setAttribute(k,v){this.attributes[k]=v}}}};
 return doc.createElement('div');
}
const problem={diagnostic:{provider:'gdrive',title:'Access denied',detail:'Check folder access',root:'/Drive/<not markup>',actions:['retry','open-drive','folder-access','untrusted-action']}};
test('Drive failure has a visible explanation, literal path, and explicit recovery actions',()=>{
 const box=dom();let calls=0;
 assert.equal(renderSourceProblem(box,problem,{retry:()=>calls++,fetchImpl:()=>calls++}),true);
 const card=box.children[0];assert.equal(card.attributes.role,'alert');assert.equal(card.children[2].textContent,'/Drive/<not markup>');
 assert.deepEqual(card.children[3].children.map(x=>x.textContent),['Retry connection','Open Google Drive','Folder access settings']);
 assert.equal(calls,0,'rendering does not open settings or retry automatically');
});
test('Retry only reruns the listing and restores the button after failure',async()=>{
 const box=dom();let retries=0;
 renderSourceProblem(box,problem,{retry:()=>{retries++;throw Error('still denied')}});
 const card=box.children[0],button=card.children[3].children[0];await button.onclick();
 assert.equal(retries,1);assert.equal(button.disabled,false);assert.equal(card.children[4].textContent,'still denied');
});
test('recovery actions POST only the selected allowlisted action and surface launch errors',async()=>{
 const box=dom(),calls=[];
 renderSourceProblem(box,problem,{fetchImpl:async(...args)=>{calls.push(args);return {ok:false,json:async()=>({error:'Could not open settings'})}}});
 const card=box.children[0];await card.children[3].children[2].onclick();
 assert.equal(calls[0][0],'/api/source-recovery/gdrive');assert.deepEqual(JSON.parse(calls[0][1].body),{action:'folder-access'});
 assert.equal(card.children[4].textContent,'Could not open settings');
});
test('non-Drive failures clear stale recovery UI for caller status rendering',()=>{
 const box=dom();renderSourceProblem(box,problem);assert.equal(renderSourceProblem(box,Error('S3 unavailable')),false);assert.equal(box.children.length,0);
});
test('file picker stays in the click gesture and never reports a restored Drive connection',()=>{
 const box=dom();let picked=0,network=0;
 renderSourceProblem(box,problem,{chooseFiles:()=>{picked++},fetchImpl:()=>{network++}});
 const card=box.children[0],button=card.children[3].children[0];
 assert.equal(button.textContent,'Choose capture files…');assert.equal(picked,0);
 button.onclick();assert.equal(picked,1);assert.equal(network,0);
 assert.match(card.children[4].textContent,/Folder browsing stays blocked/);
 assert.equal(card.children[0].textContent,'Access denied');
});
test('picker launch errors are visible and a later user gesture can retry',()=>{
 const box=dom();let calls=0;
 renderSourceProblem(box,problem,{chooseFiles:()=>{calls++;throw Error('File dialog unavailable')}});
 const card=box.children[0],button=card.children[3].children[0];
 button.onclick();assert.equal(card.children[4].textContent,'File dialog unavailable');
 button.onclick();assert.equal(calls,2);
});
